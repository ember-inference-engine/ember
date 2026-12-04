//! Complete a busy low-width refill without waiting for another transport cohort.
use super::{Decision, State};

pub(super) const WIDTH: usize = 16;

/// The ordinary decision has reserved the head and checked the announcement
/// deadline. Extend only a successful head-only reservation; never change a
/// drain, a capped head, or the minimum offer across the ranks.
pub(super) fn complete(state: &mut State, decision: &mut Decision) {
    if state.joins.len() < 2 || decision.admit.is_empty() || decision.width_deferred != 0 {
        return;
    }
    let resident = state.live.iter().copied().max().unwrap_or(0);
    let refill = WIDTH.saturating_sub(resident);
    if resident == 0 || decision.admit.len() >= refill {
        return;
    }
    let Some(round) = &state.round else { return };
    if round.free.iter().any(|&free| free < refill) {
        return;
    }
    if decision.admit.last().map(|key| key.wave) != state.joins.front().map(|head| head.wave) {
        return;
    }

    // Probe without reserving. Even if only the first lane would fit, the
    // whole remaining cohort must have arrived on every rank. No partial
    // refill, and no leapfrogging a missing cohort or an older retry.
    let extra = refill - decision.admit.len();
    let mut available = 0;
    for cohort in state.joins.iter().skip(1) {
        for lane in (0..cohort.lanes).filter(|&lane| cohort.is_ready_lane(lane)) {
            let key = cohort.key(lane);
            if !round.local.iter().all(|local| local.contains(&key)) {
                return;
            }
            available += 1;
        }
        if available >= extra {
            break;
        }
    }
    if available < extra {
        return;
    }
    decision.admit.reserve_exact(extra);
    decision.epoch += extra as u64;
    for cohort in state.joins.iter_mut().skip(1) {
        cohort.delivered = true;
        for lane in 0..cohort.lanes {
            if cohort.is_ready_lane(lane) {
                cohort.reserved[lane] = true;
                decision.admit.push(cohort.key(lane));
                if decision.admit.len() == refill {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{JoinPeers, LaneKey, Outcome, WorldAdmission};
    use std::{collections::BTreeSet, thread, time::Duration};

    #[test]
    fn complete_only_a_full_refill_and_confirm_in_fifo_order() {
        let world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
        world.announce_initial(1, 13, &[]).unwrap();
        thread::scope(|s| {
            s.spawn(|| world.enter_wave(1, 1).unwrap());
            world.enter_wave(0, 1).unwrap();
        });
        for rank in 0..2 {
            world.set_live(rank, 13);
        }
        let mut all = BTreeSet::new();
        for (wave, lanes) in [(2, 1), (3, 1), (4, 3), (5, 1)] {
            assert!(world.announce_join(wave, lanes, &[]));
            all.extend((0..lanes).map(|i| LaneKey::new(wave, i)));
        }
        let head = LaneKey::new(2, 0);
        let run = |step, peer: &BTreeSet<_>, free, retry| {
            thread::scope(|s| {
                let at = |rank, offer, held, outcome| {
                    let peers = JoinPeers {
                        decoding: rank == 0,
                    };
                    let d = world.boundary(rank, step, offer, held, peers).unwrap();
                    let results: Vec<_> = d.admit.iter().map(|&k| (k, outcome)).collect();
                    let c = world.confirm(rank, step, &results).unwrap();
                    (d, c)
                };
                let outcome = if retry {
                    Outcome::Retry
                } else {
                    Outcome::Admitted
                };
                let p = s.spawn(move || at(1, free, peer, outcome));
                let (d, c) = at(0, 32, &all, Outcome::Admitted);
                let (other_d, other_c) = p.join().unwrap();
                assert_eq!(d, other_d);
                assert_eq!(c, other_c);
                if retry {
                    assert_eq!(c.retry, d.admit);
                } else {
                    assert_eq!(c.admitted, d.admit);
                    assert_eq!(c.epoch, d.epoch);
                }
                d.admit
            })
        };
        // The missing lane is *after* the one we'd take from cohort 4.
        // Cohort 5 cannot bridge that gap, nor can one rank's larger offer.
        let mut short = all.clone();
        short.remove(&LaneKey::new(4, 2));
        assert_eq!(run(0, &short, 32, true), [head]);
        assert_eq!(run(1, &all, 2, true), [head]);
        assert_eq!(
            run(2, &all, 32, false),
            [head, LaneKey::new(3, 0), LaneKey::new(4, 0)]
        );
        for rank in 0..2 {
            world.set_live(rank, 16);
        }
        // The partial cohort still owns its FIFO position. Don't cross it
        // just to spend the third allowed wide-wave join on cohort 5.
        assert_eq!(
            run(3, &all, 32, false),
            [LaneKey::new(4, 1), LaneKey::new(4, 2)]
        );
    }

    #[test]
    fn two_ready_singletons_do_not_change_a_short_burst() {
        let world = WorldAdmission::with_timeout(1, Duration::from_secs(5));
        world.announce_initial(1, 13, &[]).unwrap();
        world.enter_wave(0, 1).unwrap();
        world.set_live(0, 13);
        let head = LaneKey::new(2, 0);
        let next = LaneKey::new(3, 0);
        assert!(world.announce_join(head.wave, 1, &[]));
        assert!(world.announce_join(next.wave, 1, &[]));
        let d = world
            .boundary(0, 0, 32, &[head, next].into(), JoinPeers::default())
            .unwrap();
        assert_eq!(d.admit, [head]);
    }
}
