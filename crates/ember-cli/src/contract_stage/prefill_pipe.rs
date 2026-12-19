//! The media ladder for a request on a package that carries a piped prefill
//! rung.
//!
//! A piped rung's captured graph runs two 4,096-row lane groups in one launch.
//! The 4,096 media cap is conservative policy agreed on ember#603 (c32156), not
//! a correctness limit: the exporter's vision arm is lane-scoped, so a wider
//! media launch would still read its own rows. Media requests therefore take
//! the serial ladder, and every package's media ladder is capped at 4,096 even
//! when its chunk is 8,192. Text ladders are unchanged.

use super::PackageContracts;
use super::{
    capacity_of, default_ladder, is_ladder_prefill, prefill_chunk, with_prefill_chunk_cap,
};

/// The widest prefill rung an image or audio request may use.
pub(crate) const MEDIA_PREFILL_CHUNK: usize = 4096;

/// Build the ladder for a request that carries an image or audio input.
///
/// The builder runs with piped rungs withheld, so every launch is serial, and
/// under a chunk cap of `min(--prefill-chunk, 4,096)`. A package with no serial
/// rung at or under the cap is a typed refusal rather than a silent wide media
/// launch.
pub(crate) fn media_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
) -> anyhow::Result<Vec<String>> {
    let serial_fits = pkg
        .model
        .graphs
        .iter()
        .filter(|graph| is_ladder_prefill(&pkg.model.graphs, graph))
        .filter(|graph| !crate::prefill_policy::is_piped_prefill(&graph.name))
        .filter_map(|graph| capacity_of(&graph.name))
        .any(|capacity| capacity > 0 && capacity <= MEDIA_PREFILL_CHUNK);
    anyhow::ensure!(
        serial_fits,
        "an image or audio request needs a serial prefill rung at or under \
         {MEDIA_PREFILL_CHUNK} tokens; this package has none"
    );
    let cap = prefill_chunk().min(MEDIA_PREFILL_CHUNK);
    crate::prefill_policy::with_piped_rungs(false, || {
        with_prefill_chunk_cap(Some(cap), || default_ladder(pkg, prompt_len, budget))
    })
}

#[cfg(test)]
mod tests {
    use super::super::prefill_chunk_tests::{gb202, graph, package};
    use super::super::{
        default_ladder, default_ladder_publisher, default_ladder_session,
        default_ladder_with_images, kind, with_prefill_chunk_cap,
    };
    use crate::serve::PrefixExact;

    /// A package with DSV41's serial rungs, the exporter's piped 8,192 rung,
    /// and the vision graph the image path needs by name.
    fn piped_package() -> super::PackageContracts {
        let mut graphs = vec![graph("init1", kind::INIT)];
        for capacity in [128usize, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096] {
            graphs.push(graph(&format!("prefill{capacity}"), kind::PREFILL));
        }
        graphs.push(graph("prefill8192-pipe", kind::PREFILL));
        graphs.push(graph("vision576", kind::VISION));
        graphs.push(graph("snapshot1", kind::SNAPSHOT));
        graphs.push(graph("decode1", kind::DECODE));
        graphs.push(graph("speculative1x1", kind::SPECULATIVE));
        package(graphs, 8192)
    }

    /// A serial package with an 8,192-token chunk: no piped marker.
    fn wide_serial_package() -> super::PackageContracts {
        let mut graphs = vec![graph("init1", kind::INIT)];
        for capacity in [256usize, 4096, 8192] {
            graphs.push(graph(&format!("prefill{capacity}"), kind::PREFILL));
        }
        graphs.push(graph("vision576", kind::VISION));
        graphs.push(graph("snapshot1", kind::SNAPSHOT));
        graphs.push(graph("decode1", kind::DECODE));
        package(graphs, 8192)
    }

    fn staged_image() -> ember_core::VisionInputs {
        ember_core::VisionInputs {
            width: 0,
            height: 0,
            num_patches: 576,
            positions: ember_core::ImagePositions::default(),
            image_tokens: 144,
            published_features: 144,
            cu_seqlens: [0, 576],
            pixel_values: Vec::new(),
            position_ids: Vec::new(),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            merge_indices: Vec::new(),
        }
    }

    fn prefills(names: &[String]) -> Vec<&str> {
        names
            .iter()
            .filter(|name| name.starts_with("prefill"))
            .map(String::as_str)
            .collect()
    }

    /// 164k is twenty full 8,192-row piped windows plus a 160-token serial
    /// tail; a 5,000-token prompt never fills the pipe and stays serial.
    #[test]
    fn a_text_prompt_takes_piped_windows_and_serial_tails() {
        let pkg = piped_package();
        let long = with_prefill_chunk_cap(Some(8192), || default_ladder(&pkg, 164_000, 1))
            .expect("the dense piped ladder builds");
        let long = prefills(&long);
        assert_eq!(
            long.iter()
                .filter(|name| **name == "prefill8192-pipe")
                .count(),
            20
        );
        assert_eq!(long.last(), Some(&"prefill256"));

        let short = with_prefill_chunk_cap(Some(8192), || default_ladder(&pkg, 5_000, 1))
            .expect("the dense serial ladder builds");
        assert_eq!(prefills(&short), ["prefill4096", "prefill1024"]);
    }

    /// The MTP publisher ladder is the serving path for text prompts; it takes
    /// the same piped windows and the same serial tail.
    #[test]
    fn the_mtp_publisher_ladder_takes_piped_windows() {
        let pkg = piped_package();
        let (names, windows) =
            with_prefill_chunk_cap(Some(8192), || default_ladder_publisher(&pkg, 164_000, 1, 0))
                .expect("the publisher piped ladder builds");
        let prefill_names = prefills(&names);
        assert_eq!(
            prefill_names
                .iter()
                .filter(|name| **name == "prefill8192-pipe")
                .count(),
            20
        );
        assert_eq!(prefill_names.last(), Some(&"prefill256"));
        let mut next = 0usize;
        for (name, window) in names.iter().zip(windows) {
            let Some((start, end)) = window.filter(|_| name.starts_with("prefill")) else {
                continue;
            };
            assert_eq!(
                start, next,
                "a publisher window leaves a gap: {name} {start}"
            );
            next = end;
        }
        assert_eq!(next, 164_000, "the publisher windows cover the prompt");
    }

    /// An image prompt takes the serial ladder even when it is short, and an
    /// image plus a long text still uses serial windows only.
    #[test]
    fn an_image_prompt_never_takes_the_piped_rung() {
        let pkg = piped_package();
        let image = staged_image();
        let short = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_with_images(&pkg, 5_000, 1, std::slice::from_ref(&image), None)
        })
        .expect("the image ladder builds");
        assert_eq!(prefills(&short), ["prefill4096", "prefill1024"]);

        let long = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_with_images(&pkg, 164_000, 1, &[image], None)
        })
        .expect("the long image ladder builds");
        let long = prefills(&long);
        assert!(
            long.iter().all(|name| !name.contains("pipe")),
            "an image prompt selected the piped rung: {long:?}"
        );
        assert_eq!(
            long.iter().filter(|name| **name == "prefill4096").count(),
            40
        );
        assert_eq!(long.last(), Some(&"prefill256"));
    }

    /// The 4,096 media cap is policy for every package, not only one carrying
    /// the marker: a non-piped 8,192 chunk serves an image in 4,096 windows.
    #[test]
    fn a_non_piped_chunk_8192_media_ladder_is_capped_at_4096() {
        let pkg = wide_serial_package();
        let long = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_with_images(&pkg, 164_000, 1, &[staged_image()], None)
        })
        .expect("the wide serial image ladder builds");
        let long = prefills(&long);
        assert_eq!(
            long.iter().filter(|name| **name == "prefill4096").count(),
            40,
            "the media ladder keeps the 4,096 windows: {long:?}"
        );
        assert!(
            long.iter().all(|name| *name != "prefill8192"),
            "the media ladder took the package's 8,192 serial rung: {long:?}"
        );
        assert_eq!(long.last(), Some(&"prefill256"));
    }

    /// A package whose only 8,192 rung is piped cannot serve an image: there is
    /// no serial rung for the media ladder.
    #[test]
    fn an_image_request_refuses_a_package_with_only_a_piped_rung() {
        let graphs = vec![
            graph("init1", kind::INIT),
            graph("prefill8192-pipe", kind::PREFILL),
            graph("vision576", kind::VISION),
            graph("snapshot1", kind::SNAPSHOT),
            graph("decode1", kind::DECODE),
        ];
        let pkg = package(graphs, 8192);
        let err = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_with_images(&pkg, 5_000, 1, &[staged_image()], None)
        })
        .expect_err("an image needs a serial rung");
        assert!(
            err.to_string().contains("serial prefill rung"),
            "the refusal names the missing arm: {err}"
        );
    }

    /// A non-piped package whose serial rungs are all wider than the media cap
    /// is refused too; the cap is not conditioned on the marker.
    #[test]
    fn an_image_request_refuses_serial_rungs_wider_than_the_media_cap() {
        let graphs = vec![
            graph("init1", kind::INIT),
            graph("prefill8192", kind::PREFILL),
            graph("vision576", kind::VISION),
            graph("snapshot1", kind::SNAPSHOT),
            graph("decode1", kind::DECODE),
        ];
        let pkg = package(graphs, 8192);
        let err = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_with_images(&pkg, 5_000, 1, &[staged_image()], None)
        })
        .expect_err("an image needs a serial rung at or under 4,096");
        assert!(
            err.to_string().contains("serial prefill rung"),
            "the refusal names the missing arm: {err}"
        );
    }

    /// A session checkpoint is restorable only at a launch boundary. A page
    /// boundary at 8,192 can sit at the end of a piped step; a 4,096 boundary
    /// inside the step forces the serial rung before the snapshot.
    #[test]
    fn a_session_checkpoint_inside_a_piped_step_is_only_at_its_end() {
        let pkg = piped_package();
        let (names, windows) = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_session(&pkg, 16_384, 1, 0, 4_096, 8_192, PrefixExact::Off)
        })
        .expect("the 8,192 session ladder builds");
        assert_eq!(
            prefills(&names),
            ["prefill8192-pipe", "prefill8192-pipe"],
            "a page boundary at the step end keeps both windows piped"
        );
        let snapshot = names
            .iter()
            .position(|name| name == "snapshot1")
            .expect("the session ladder checkpoints");
        assert_eq!(snapshot, 2, "the checkpoint follows the first piped step");
        assert_eq!(windows[1], Some((0, 8_192)));

        let (names, windows) = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_session(&pkg, 16_384, 1, 0, 4_096, 4_096, PrefixExact::Off)
        })
        .expect("the 4,096 session ladder builds");
        assert_eq!(
            prefills(&names),
            ["prefill4096", "prefill8192-pipe", "prefill4096"],
            "a 4,096 checkpoint takes the serial rung and the next full window is piped"
        );
        let snapshot = names
            .iter()
            .position(|name| name == "snapshot1")
            .expect("the session ladder checkpoints");
        assert_eq!(snapshot, 2);
        assert_eq!(windows[1], Some((0, 4_096)));
        assert_eq!(
            windows[3],
            Some((4_096, 12_288)),
            "the piped step starts after the serial checkpoint"
        );
    }

    /// The live gb202 package declares no piped marker. Its dense ladder and
    /// its full publisher `(names, windows)` result must stay exactly the
    /// pre-change serial ones, tail and snapshot order included.
    #[test]
    fn the_live_package_ladder_is_unchanged_without_a_pipe_marker() {
        let (model, _plan) = gb202();
        let pkg = package(model.graphs.clone(), 0);
        let long = with_prefill_chunk_cap(Some(4096), || default_ladder(&pkg, 164_000, 1))
            .expect("the live package ladder builds");
        let mut expected = vec!["init1".to_string()];
        expected.extend(std::iter::repeat_n("prefill4096".to_string(), 40));
        expected.push("prefill256".to_string());
        expected.push("snapshot1".to_string());
        assert_eq!(long, expected);

        let short = with_prefill_chunk_cap(Some(4096), || default_ladder(&pkg, 5_000, 1))
            .expect("the live package short ladder builds");
        assert_eq!(short, ["init1", "prefill4096", "prefill1024", "snapshot1"]);

        // The publisher path is not the dense one: compare its whole result,
        // including windows, because the piped selector changed how a window
        // is sized.
        let (names, windows) =
            with_prefill_chunk_cap(Some(4096), || default_ladder_publisher(&pkg, 9_000, 1, 0))
                .expect("the live package publisher ladder builds");
        assert_eq!(
            names,
            [
                "init1",
                "prefill4096",
                "prefill4096",
                "prefill1024",
                "snapshot1",
                "speculative1x1",
                "snapshot1"
            ]
        );
        assert_eq!(
            windows,
            [
                None,
                Some((0, 4_096)),
                Some((4_096, 8_192)),
                Some((8_192, 9_000)),
                None,
                None,
                None
            ]
        );
    }

    /// A zero-capacity publisher rung can stage no token, so the publisher
    /// refuses it rather than walking the prompt one token at a time.
    #[test]
    fn a_zero_capacity_publisher_rung_is_refused() {
        let graphs = vec![
            graph("init1", kind::INIT),
            graph("prefill0", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("speculative1x1", kind::SPECULATIVE),
        ];
        let pkg = package(graphs, 8192);
        let err = default_ladder_publisher(&pkg, 100, 1, 0)
            .expect_err("a zero-capacity rung stages no token");
        assert!(
            err.to_string().contains("no prefill bucket"),
            "the refusal names the missing bucket: {err}"
        );
    }
}
