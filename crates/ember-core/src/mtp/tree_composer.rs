//! Hybrid Multi-Branch Narrow Verification Tree Composer
//! (`1,000+ tok/s` C=1 & `150+ tok/s` C=32).
//!
//! Assembles up to four complementary speculative proposal streams into a single
//! bounded `W_tree <= 16` topological verification tree compatible bit-for-bit
//! with `narrow-tree-verify{B}x{W}-drafts{D}` (`up-hyperflare-recipes#279`) and
//! `crate::suffix_draft::{build_tree_ancestor_masks, verify_tree_speculation_step}`:
//!
//! 1. **Grammar-Forced Prefix (`GrammarForced`)**: deterministic zero-branch tokens
//!    forced by a JSON/tool-call grammar (`#2755`), chained directly off root.
//! 2. **DSpark Primary Chain (`DsparkPrimary`)**: autoregressive probabilistic draft
//!    chain (`d <= 7`), deduplicated against any shared prefix already in the tree.
//! 3. **Cross-Session `FleetCorpusSa` Branch (`FleetCorpusSa`)**: walks the shared
//!    prefix from root and grafts an exact-match continuation chain at the exact
//!    divergence node (`#2746`), so DSpark and SA-16 verify simultaneously in ONE
//!    single forward pass instead of discarding either proposal.
//! 4. **DSpark Top-2 Runner-Up Forks (`DsparkRunnerUp`)**: highest-probability
//!    runner-up alternatives grafted onto remaining tree capacity (`<= max_width`).
//!
//! Pure Rust, `0` `unsafe` blocks, deterministic topological ordering (`parent < idx`),
//! exact `(W, W)` FlashMLA/DSA attention mask expansion, and race-free in-place
//! KV-slot compaction (`src >= dst` invariant).

use crate::error::{Error, Result};
use crate::suffix_draft::{
    build_tree_ancestor_masks, verify_tree_speculation_step, TreeBranchProposal, TreeVerifyNode,
};

/// Maximum verification tree width supported by `narrow-tree-verify{B}x{W}-drafts{D}` graphs.
pub const MAX_NARROW_TREE_WIDTH: usize = 16;

/// Where [`compose_narrow_verify_tree_at`] begins walking/grafting `sa_extension`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SaAttachmentPoint {
    /// Start at root `0` (immediately after `root_token_id`), walk any shared
    /// prefix with `grammar_forced_prefix` / `dspark_chain`, and graft at the
    /// exact divergence node.
    #[default]
    FromRoot,
    /// Attach directly after the deepest valid primary chain tip
    /// (`grammar_forced_prefix` + matching `dspark_chain`), matching
    /// post-DSpark SA tail continuations (`#2746` / `sa_tail.rs`) without
    /// requiring callers to prepend `dspark_chain`.
    AfterPrimaryTip,
}

#[inline]
fn sanitize_prob(p: f64) -> f64 {
    if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Proposal origin tag for diagnostics and acceptance attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TreeSourceKind {
    /// Committed root token at node `0` (`parent = -1`).
    Root,
    /// Deterministic grammar-forced single-token continuation.
    GrammarForced,
    /// Primary autoregressive DSpark/MTP speculative draft.
    DsparkPrimary,
    /// High-probability DSpark top-2 sibling runner-up fork.
    DsparkRunnerUp,
    /// Cross-session / prompt-self Suffix Automaton (SA-16) exact continuation.
    FleetCorpusSa,
}

/// One DSpark primary draft step with optional top-2 runner-up alternative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsparkDraftStep {
    pub token_id: u32,
    pub prob: f64,
    pub runner_up_token_id: Option<u32>,
    pub runner_up_prob: f64,
}

/// Composer budget & pruning knobs for building a narrow verification tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeComposerConfig {
    /// Hard maximum node count including root `0` (`1..=16`).
    pub max_width: usize,
    /// Maximum depth (edges from root `0`: `0` when `max_width == 1`, or
    /// `1..=max_width - 1` when `max_width >= 2`).
    pub max_depth: usize,
    /// Minimum runner-up probability required to spend a tree slot on a DSpark fork.
    pub min_runner_up_prob: f64,
    /// Maximum nodes allocated to the grafted `FleetCorpusSa` continuation branch.
    pub max_sa_branch_nodes: usize,
}

impl Default for TreeComposerConfig {
    fn default() -> Self {
        Self {
            max_width: MAX_NARROW_TREE_WIDTH,
            max_depth: 15,
            min_runner_up_prob: 0.15,
            max_sa_branch_nodes: 12,
        }
    }
}

impl TreeComposerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_width == 0 || self.max_width > MAX_NARROW_TREE_WIDTH {
            return Err(Error::Format(format!(
                "narrow tree max_width ({}) must be in 1..={MAX_NARROW_TREE_WIDTH}",
                self.max_width
            )));
        }
        let max_allowed_depth = self.max_width - 1;
        if (self.max_width == 1 && self.max_depth != 0)
            || (self.max_width > 1 && (self.max_depth == 0 || self.max_depth > max_allowed_depth))
        {
            return Err(Error::Format(format!(
                "narrow tree max_depth ({}) must be {} for max_width {}",
                self.max_depth,
                if self.max_width == 1 {
                    "0".to_owned()
                } else {
                    format!("in 1..={max_allowed_depth}")
                },
                self.max_width
            )));
        }
        if !self.min_runner_up_prob.is_finite() || !(0.0..=1.0).contains(&self.min_runner_up_prob) {
            return Err(Error::Format(format!(
                "min_runner_up_prob ({}) must be finite in 0.0..=1.0",
                self.min_runner_up_prob
            )));
        }
        Ok(())
    }
}

/// One topologically ordered node inside a [`ComposedVerifyTree`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComposedTreeNode {
    /// Node index (`0..width`).
    pub index: usize,
    /// Parent index (`-1` for root `0`, strictly `< index` for non-root nodes).
    pub parent: i32,
    /// Token id staged into this tree slot.
    pub token_id: u32,
    /// Rotary position offset relative to root `0` (`0` at root, `parent.depth + 1` for children).
    pub position_delta: u32,
    /// Proposal origin tag.
    pub source: TreeSourceKind,
    /// Estimated single-step acceptance probability prior (for tree EV scoring).
    pub prior_prob: f64,
}

/// Single in-place KV-slot compaction move (`src_slot -> dst_slot`) after verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCompactionMove {
    pub src_slot: usize,
    pub dst_slot: usize,
}

/// Complete verification tree ready for `narrow-tree-verify{B}x{W}-drafts{D}` staging.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposedVerifyTree {
    pub nodes: Vec<ComposedTreeNode>,
    pub parents: Vec<i32>,
    pub ancestor_masks: Vec<u32>,
    pub positions_delta: Vec<u32>,
    /// Number of nodes shared across >= 2 proposal streams via prefix deduplication.
    pub deduplicated_prefix_hits: usize,
    /// Number of distinct non-root branches (leaf count).
    pub leaf_count: usize,
}

impl ComposedVerifyTree {
    /// Total tree width `W` (including root `0`).
    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.nodes.len()
    }

    /// Expand per-node ancestor bitmasks into a row-major `(W, W)` boolean FlashMLA/DSA mask
    /// (`mask[q * W + k] == true` iff node `k` is an ancestor of or equal to node `q`).
    ///
    /// Matches `up-hyperflare-recipes#279::expand_causal_mask_matrix` bit-for-bit.
    #[must_use]
    pub fn expand_causal_mask_matrix(&self) -> Vec<bool> {
        let w = self.width();
        let mut out = vec![false; w * w];
        for (q, &mask) in self.ancestor_masks.iter().enumerate() {
            for k in 0..w {
                out[q * w + k] = ((mask >> k) & 1) != 0;
            }
        }
        out
    }

    /// Compute race-free sequential in-place KV-slot compaction moves for an accepted
    /// root-to-node path `[0, n1, n2, ...]`.
    ///
    /// Because the tree is topologically ordered (`parent < child`), every path index
    /// strictly increases and satisfies `src_slot >= dst_slot`, guaranteeing sequential
    /// copies never clobber an uncopied source slot.
    pub fn plan_kv_compaction(&self, accepted_path: &[usize]) -> Result<Vec<KvCompactionMove>> {
        if accepted_path.is_empty() || accepted_path[0] != 0 {
            return Err(Error::Format(
                "accepted_path must be non-empty and start at root node 0".into(),
            ));
        }
        let w = self.width();
        let mut moves = Vec::new();
        for (dst, &src) in accepted_path.iter().enumerate() {
            if src >= w {
                return Err(Error::Format(format!(
                    "accepted_path node {src} out of bounds for tree width {w}"
                )));
            }
            if dst > 0 {
                let prev = accepted_path[dst - 1];
                if self.nodes[src].parent != prev as i32 {
                    return Err(Error::Format(format!(
                        "accepted_path break: node {src} parent is {}, expected {prev}",
                        self.nodes[src].parent
                    )));
                }
            }
            if src != dst {
                debug_assert!(src > dst, "topological tree guarantees src >= dst");
                moves.push(KvCompactionMove {
                    src_slot: src,
                    dst_slot: dst,
                });
            }
        }
        Ok(moves)
    }

    /// Expected number of accepted tokens per step (including the guaranteed bonus token),
    /// clamping mutually exclusive sibling conditional priors under each parent so
    /// `sum_{c in children(u)} P(c | u) <= 1.0` and sanitizing non-finite priors to `0.0`.
    #[must_use]
    pub fn expected_tokens_per_step(&self) -> f64 {
        let n = self.nodes.len();
        if n == 0 {
            return 0.0;
        }
        let mut path_prob = vec![0.0f64; n];
        let mut remaining_child_mass = vec![1.0f64; n];
        path_prob[0] = 1.0;
        let mut expected_drafts = 0.0f64;
        for (idx, node) in self.nodes.iter().enumerate().skip(1) {
            let parent = node.parent as usize;
            let raw_p = sanitize_prob(node.prior_prob);
            let eff_cond = raw_p.min(remaining_child_mass[parent]);
            remaining_child_mass[parent] = (remaining_child_mass[parent] - eff_cond).max(0.0);
            let p_node = (path_prob[parent] * eff_cond).clamp(0.0, 1.0);
            path_prob[idx] = p_node;
            expected_drafts += p_node;
        }
        1.0 + expected_drafts
    }

    /// Run exact lossless multi-branch verification via [`verify_tree_speculation_step`]
    /// and trace both the emitted token sequence and exact accepted node path + KV compaction.
    ///
    /// `draft_probs_by_node[i]` may be `Some(&[f64])` for probabilistic DSpark primary nodes
    /// or `None` for point-mass branches (`GrammarForced`, `DsparkRunnerUp`, `FleetCorpusSa`).
    pub fn verify_lossless(
        &self,
        target_probs: &[&[f64]],
        draft_probs_by_node: &[Option<&[f64]>],
        u_nodes: &[f64],
        u_final: f64,
    ) -> Result<TreeVerificationResult> {
        let n = self.width();
        if target_probs.len() != n || draft_probs_by_node.len() != n || u_nodes.len() != n {
            return Err(Error::Format(format!(
                "verification inputs must match tree width {n}"
            )));
        }
        let mut spec_nodes = Vec::with_capacity(n);
        for (idx, node) in self.nodes.iter().enumerate() {
            if idx == 0 {
                spec_nodes.push(TreeVerifyNode {
                    parent: None,
                    proposal: None,
                });
            } else {
                let proposal = match draft_probs_by_node[idx] {
                    Some(q) => TreeBranchProposal::Probabilistic {
                        token_id: node.token_id as usize,
                        draft_probs: q,
                    },
                    None => TreeBranchProposal::PointMass {
                        token_id: node.token_id as usize,
                    },
                };
                spec_nodes.push(TreeVerifyNode {
                    parent: Some(node.parent as usize),
                    proposal: Some(proposal),
                });
            }
        }

        let emitted = verify_tree_speculation_step(&spec_nodes, target_probs, u_nodes, u_final);
        // Reconstruct accepted node path along the tree (all emitted tokens except the final bonus token).
        let mut accepted_path = vec![0usize];
        let mut cur = 0usize;
        for &tok in emitted.iter().take(emitted.len().saturating_sub(1)) {
            if let Some(child) = self
                .nodes
                .iter()
                .find(|nd| nd.parent == cur as i32 && nd.token_id as usize == tok)
            {
                accepted_path.push(child.index);
                cur = child.index;
            } else {
                break;
            }
        }
        let kv_compaction = self.plan_kv_compaction(&accepted_path)?;
        Ok(TreeVerificationResult {
            emitted_tokens: emitted,
            accepted_path,
            kv_compaction,
        })
    }
}

/// Complete output of verifying a [`ComposedVerifyTree`] against target distributions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerificationResult {
    /// Lossless target-distribution tokens emitted by this step (always `>= 1`).
    pub emitted_tokens: Vec<usize>,
    /// Sequence of accepted tree node indices starting at root `0`.
    pub accepted_path: Vec<usize>,
    /// Minimal race-free in-place KV-slot compaction moves (`src >= dst`).
    pub kv_compaction: Vec<KvCompactionMove>,
}

/// Compose a topological `W <= cfg.max_width` narrow verification tree fusing
/// grammar-forced tokens, DSpark primary chain, `FleetCorpusSa` continuation
/// (starting from root `0` via [`SaAttachmentPoint::FromRoot`]), and DSpark
/// top-2 runner-up forks with automatic prefix deduplication.
pub fn compose_narrow_verify_tree(
    root_token_id: u32,
    grammar_forced_prefix: &[u32],
    dspark_chain: &[DsparkDraftStep],
    sa_extension: &[u32],
    sa_prior_prob: f64,
    cfg: TreeComposerConfig,
) -> Result<ComposedVerifyTree> {
    compose_narrow_verify_tree_at(
        root_token_id,
        grammar_forced_prefix,
        dspark_chain,
        sa_extension,
        sa_prior_prob,
        SaAttachmentPoint::FromRoot,
        cfg,
    )
}

/// Compose a topological `W <= cfg.max_width` narrow verification tree with an
/// explicit [`SaAttachmentPoint`] for `sa_extension`.
///
/// Grammar-forced invariants:
/// - Every node with a [`TreeSourceKind::GrammarForced`] child has a single
///   grammar-legal continuation; DSpark, SA, and runner-up branches NEVER waste
///   tree slots on grammar-illegal (`p = 0`) siblings at forced positions.
/// - Phase 4 runner-up forks are ranked by **marginal reach EV**
///   (`path_prob[parent] * alt_prob`) rather than raw conditional probability.
pub fn compose_narrow_verify_tree_at(
    root_token_id: u32,
    grammar_forced_prefix: &[u32],
    dspark_chain: &[DsparkDraftStep],
    sa_extension: &[u32],
    sa_prior_prob: f64,
    sa_attachment: SaAttachmentPoint,
    cfg: TreeComposerConfig,
) -> Result<ComposedVerifyTree> {
    cfg.validate()?;
    let sa_prior_prob = sanitize_prob(sa_prior_prob);

    let mut nodes = Vec::with_capacity(cfg.max_width);
    let mut node_path_prob = Vec::with_capacity(cfg.max_width);
    let mut remaining_child_mass = Vec::with_capacity(cfg.max_width);
    nodes.push(ComposedTreeNode {
        index: 0,
        parent: -1,
        token_id: root_token_id,
        position_delta: 0,
        source: TreeSourceKind::Root,
        prior_prob: 1.0,
    });
    node_path_prob.push(1.0);
    remaining_child_mass.push(1.0);

    let mut deduplicated_prefix_hits = 0usize;

    let find_child = |nodes: &[ComposedTreeNode], parent: usize, tok: u32| -> Option<usize> {
        nodes
            .iter()
            .find(|n| n.parent == parent as i32 && n.token_id == tok)
            .map(|n| n.index)
    };

    let find_grammar_forced_child =
        |nodes: &[ComposedTreeNode], parent: usize| -> Option<(usize, u32)> {
            nodes
                .iter()
                .find(|n| n.parent == parent as i32 && n.source == TreeSourceKind::GrammarForced)
                .map(|n| (n.index, n.token_id))
        };

    let push_child = |nodes: &mut Vec<ComposedTreeNode>,
                      node_path_prob: &mut Vec<f64>,
                      remaining_child_mass: &mut Vec<f64>,
                      parent: usize,
                      tok: u32,
                      source: TreeSourceKind,
                      prior_prob: f64|
     -> Option<usize> {
        let next_depth = (nodes[parent].position_delta as usize) + 1;
        if nodes.len() >= cfg.max_width || next_depth > cfg.max_depth {
            return None;
        }
        let clean_prob = sanitize_prob(prior_prob);
        let eff_cond = clean_prob.min(remaining_child_mass[parent]);
        remaining_child_mass[parent] = (remaining_child_mass[parent] - eff_cond).max(0.0);
        let p_node = (node_path_prob[parent] * eff_cond).clamp(0.0, 1.0);
        let idx = nodes.len();
        nodes.push(ComposedTreeNode {
            index: idx,
            parent: parent as i32,
            token_id: tok,
            position_delta: next_depth as u32,
            source,
            prior_prob: clean_prob,
        });
        node_path_prob.push(p_node);
        remaining_child_mass.push(1.0);
        Some(idx)
    };

    // 1. Deterministic grammar-forced prefix directly off root (zero branching).
    let mut grammar_tip = 0usize;
    for &tok in grammar_forced_prefix {
        if let Some(next) = push_child(
            &mut nodes,
            &mut node_path_prob,
            &mut remaining_child_mass,
            grammar_tip,
            tok,
            TreeSourceKind::GrammarForced,
            1.0,
        ) {
            grammar_tip = next;
        } else {
            break;
        }
    }

    // 2. Primary DSpark chain from root (deduplicating against grammar prefix
    //    when it agrees, and never allocating grammar-illegal p=0 siblings at
    //    forced positions). Record `(parent_idx, alt_tok, alt_prob, reach_ev)`.
    let mut runner_up_candidates: Vec<(usize, u32, f64, f64)> = Vec::new();
    let mut dspark_cur = 0usize;
    for step in dspark_chain {
        if let Some((forced_idx, forced_tok)) = find_grammar_forced_child(&nodes, dspark_cur) {
            if step.token_id == forced_tok {
                deduplicated_prefix_hits += 1;
                dspark_cur = forced_idx;
                continue;
            }
            // DSpark disagreed with the mathematically unique forced token:
            // this token and all downstream tokens conditioned on it have p = 0.
            break;
        }
        if let Some(alt) = step.runner_up_token_id {
            let alt_prob = sanitize_prob(step.runner_up_prob);
            if alt != step.token_id && alt_prob >= cfg.min_runner_up_prob {
                let reach_ev = node_path_prob[dspark_cur] * alt_prob;
                runner_up_candidates.push((dspark_cur, alt, alt_prob, reach_ev));
            }
        }
        if let Some(existing) = find_child(&nodes, dspark_cur, step.token_id) {
            deduplicated_prefix_hits += 1;
            dspark_cur = existing;
        } else if let Some(next) = push_child(
            &mut nodes,
            &mut node_path_prob,
            &mut remaining_child_mass,
            dspark_cur,
            step.token_id,
            TreeSourceKind::DsparkPrimary,
            step.prob,
        ) {
            dspark_cur = next;
        } else {
            break;
        }
    }

    // 3. Cross-session FleetCorpusSa branch: either walk from root and graft at
    //    divergence, or attach directly after the deepest valid primary tip.
    let primary_tip = if nodes[dspark_cur].position_delta >= nodes[grammar_tip].position_delta {
        dspark_cur
    } else {
        grammar_tip
    };
    let mut sa_cur = match sa_attachment {
        SaAttachmentPoint::FromRoot => 0usize,
        SaAttachmentPoint::AfterPrimaryTip => primary_tip,
    };
    let mut sa_added = 0usize;
    for &tok in sa_extension {
        if let Some((forced_idx, forced_tok)) = find_grammar_forced_child(&nodes, sa_cur) {
            if tok == forced_tok {
                deduplicated_prefix_hits += 1;
                sa_cur = forced_idx;
                continue;
            }
            // Do not graft grammar-illegal SA siblings at a forced position.
            break;
        }
        if let Some(existing) = find_child(&nodes, sa_cur, tok) {
            deduplicated_prefix_hits += 1;
            sa_cur = existing;
            continue;
        }
        if sa_added >= cfg.max_sa_branch_nodes {
            break;
        }
        if let Some(next) = push_child(
            &mut nodes,
            &mut node_path_prob,
            &mut remaining_child_mass,
            sa_cur,
            tok,
            TreeSourceKind::FleetCorpusSa,
            sa_prior_prob,
        ) {
            sa_cur = next;
            sa_added += 1;
        } else {
            break;
        }
    }

    // 4. Highest marginal-reach-EV (`path_prob[parent] * alt_prob`) DSpark
    //    top-2 runner-up forks into remaining tree slots.
    runner_up_candidates.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    for (parent_idx, alt_tok, alt_prob, _reach_ev) in runner_up_candidates {
        if nodes.len() >= cfg.max_width {
            break;
        }
        if find_grammar_forced_child(&nodes, parent_idx).is_some() {
            continue;
        }
        if find_child(&nodes, parent_idx, alt_tok).is_some() {
            deduplicated_prefix_hits += 1;
            continue;
        }
        let _ = push_child(
            &mut nodes,
            &mut node_path_prob,
            &mut remaining_child_mass,
            parent_idx,
            alt_tok,
            TreeSourceKind::DsparkRunnerUp,
            alt_prob,
        );
    }

    let parents: Vec<i32> = nodes.iter().map(|n| n.parent).collect();
    let positions_delta: Vec<u32> = nodes.iter().map(|n| n.position_delta).collect();
    let ancestor_masks = build_tree_ancestor_masks(&parents);

    let mut has_child = vec![false; nodes.len()];
    for node in nodes.iter().skip(1) {
        has_child[node.parent as usize] = true;
    }
    let leaf_count = has_child.iter().filter(|&&c| !c).count();

    Ok(ComposedVerifyTree {
        nodes,
        parents,
        ancestor_masks,
        positions_delta,
        deduplicated_prefix_hits,
        leaf_count,
    })
}

#[cfg(test)]
mod tests;
