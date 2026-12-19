//! The kernel-argument shape tests, moved out of `lib.rs` unchanged.
    use super::*;

    /// A package graph is untrusted bytes. This fixture is the real signed
    /// `decode1` graph from the reference package; the widths are the argument
    /// lengths that fixture itself declares, which is what a correctly loaded
    /// module reports (`cuFuncGetParamInfo`) for every node in it. Shortening
    /// one record's final argument is exactly the hostile-package shape: the
    /// driver would copy that parameter's full width past the block.
    #[test]
    fn a_hostile_graph_record_cannot_shorten_a_kernel_argument() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let node = graph
            .nodes()
            .find(|node| node.args.last().is_some_and(|arg| arg.len() > 8))
            .expect("the fixture has a node with a wide final argument");
        let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();

        assert_eq!(check_kernel_argument_widths(&widths, &node.args), Ok(()));

        let mut hostile = node.args.clone();
        let index = hostile.len() - 1;
        let width = hostile[index].len();
        hostile[index].truncate(width - 1);
        assert_eq!(
            check_kernel_argument_widths(&widths, &hostile),
            Err(ArgumentRefusal::ShortArgument {
                index,
                got: width - 1,
                width,
            })
        );
    }

    /// Dropping an argument leaves the driver reading a pointer past the
    /// pointer array; the refusal is decided before `cuGraphAddKernelNode`.
    #[test]
    fn a_hostile_graph_record_cannot_drop_a_kernel_argument() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let node = graph
            .nodes()
            .find(|node| node.args.len() > 2)
            .expect("the fixture has a multi-argument node");
        let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();
        let mut hostile = node.args.clone();
        hostile.pop();
        assert_eq!(
            check_kernel_argument_widths(&widths, &hostile),
            Err(ArgumentRefusal::TooFewArguments {
                args: widths.len() - 1,
                params: widths.len(),
            })
        );
    }

    /// The whole real graph is self-consistent under the same check, so the
    /// refusal above is not rejecting the fixture wholesale.
    #[test]
    fn the_real_decode_graph_satisfies_its_measured_widths() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let mut nodes = 0usize;
        for node in graph.nodes() {
            let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();
            assert_eq!(
                check_kernel_argument_widths(&widths, &node.args),
                Ok(()),
                "cat[{}]",
                node.catalog
            );
            nodes += 1;
        }
        assert!(nodes > 100, "{nodes} nodes");
    }

    /// Each argument starts on a 64-byte boundary and a zero-length argument
    /// still gets its own block, so every offset `pointers` returns is inside
    /// the allocation even for a degenerate record.
    #[test]
    fn aligned_args_rounds_every_block_to_64() {
        let args = vec![vec![1u8], vec![2u8; 128], Vec::new(), vec![3u8; 65]];
        let aligned = AlignedArgs::new(&args).unwrap();
        let offsets: Vec<(usize, usize)> = aligned.offsets.clone();
        assert_eq!(offsets, vec![(0, 1), (64, 128), (192, 0), (256, 65)]);
        let pointers = aligned.pointers();
        assert_eq!(pointers.len(), 4);
        assert!(pointers.iter().all(|p| !p.is_null()));

        let empty = AlignedArgs::new(&[]).unwrap();
        assert!(empty.pointers().is_empty());
    }

    /// Reusing a dirty slot must not expose the previous node's padding or
    /// round up its declared width for the driver's argument-width check.
    #[test]
    fn repacking_kernel_arguments_preserves_values_widths_and_zero_padding() {
        let graph = ember_core::Graph::parse(include_bytes!(
            "../../../../fixtures/graph-28-decode1.bin"
        ))
        .unwrap();
        let mut scratch = AlignedArgs::default();
        let wide = [vec![0xff; 512]];
        let mixed = [vec![1; 4], vec![], vec![3; 65], vec![4; 128]];
        for args in [&wide[..], &mixed[..], &[]]
            .into_iter()
            .chain(graph.nodes().map(|node| node.args.as_slice()))
        {
            let packed = scratch.pack(args).unwrap();
            assert!(packed.lengths().eq(args.iter().map(Vec::len)));
            packed.with_pointers(|ptrs| {
                assert_eq!(ptrs.len(), args.len());
                for (&ptr, arg) in ptrs.iter().zip(args) {
                    assert_eq!(ptr as usize % 64, 0);
                    let padded = arg.len().max(1).div_ceil(64) * 64;
                    // SAFETY: pack initialized the full rounded slot, and
                    // scratch cannot be repacked while the view is borrowed.
                    let slot = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), padded) };
                    assert_eq!(&slot[..arg.len()], arg);
                    assert!(slot[arg.len()..].iter().all(|&byte| byte == 0));
                }
            });
        }
    }
