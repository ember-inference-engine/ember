    use super::*;

    #[test]
    fn graph_arguments_must_cover_each_loaded_kernel_parameter() {
        let widths = [8, 128];
        let mut args = vec![vec![0; 8], vec![0; 128]];
        assert_eq!(check_kernel_argument_widths(&widths, &args), Ok(()));
        args[1].truncate(127);
        assert_eq!(
            check_kernel_argument_widths(&widths, &args),
            Err(ArgumentRefusal::ShortArgument { index: 1, got: 127, width: 128 })
        );
        args.pop();
        assert_eq!(
            check_kernel_argument_widths(&widths, &args),
            Err(ArgumentRefusal::TooFewArguments { args: 1, params: 2 })
        );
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
        assert_eq!(aligned.layout.size(), 384);
        let pointers = aligned.pointers();
        assert_eq!(pointers.len(), 4);
        assert!(pointers.iter().all(|p| !p.is_null()));

        let empty = AlignedArgs::new(&[]).unwrap();
        assert_eq!(empty.layout.size(), 64);
        assert!(empty.pointers().is_empty());
    }

#[test]
    fn aligned_arg_arena_matches_aligned_args_and_drops_offset_vectors() {
        let node_args: Vec<_> = (0..2048).map(|i| vec![vec![i as u8; i % 137], vec![], vec![0xff; 16]]).collect();

        // Force multiple slab transitions (starting small) to verify slab
        // pointer stability across growth.
        let mut arena = AlignedArgArena::with_node_hint(1);
        let mut recorded: Vec<(Vec<*mut std::ffi::c_void>, Vec<usize>)> =
            Vec::with_capacity(node_args.len());
        for args in &node_args {
            let arg_ref = arena.push(args).expect("arena push");
            let lengths: Vec<usize> = arg_ref.lengths().collect();
            let mut ptrs_inline = Vec::new();
            arg_ref.with_pointers(|ps| ptrs_inline.extend_from_slice(ps));
            assert_eq!(ptrs_inline, arg_ref.pointers());
            assert_eq!(lengths.len(), args.len());
            recorded.push((ptrs_inline, lengths));
        }
        assert!(arena.slab_count() >= 2, "must exercise multi-slab growth");
        let retained = arena.into_retained();
        assert!(
            retained.len() < node_args.len() / 50,
            "expected >50x slab-level retention compression, got {} slabs for {} nodes",
            retained.len(),
            node_args.len()
        );
        assert!(
            retained.iter().all(|slab| slab.offsets.capacity() == 0),
            "retained slabs must carry zero per-node offset vectors"
        );

        // Verify every previously recorded pointer stayed intact after all
        // subsequent slab allocations and `into_retained()`, matching
        // `AlignedArgs::new` byte for byte including zero padding.
        for ((ptrs, lengths), args) in recorded.iter().zip(&node_args) {
            let reference = AlignedArgs::new(args).expect("reference AlignedArgs");
            let ref_ptrs = reference.pointers();
            assert_eq!(ptrs.len(), ref_ptrs.len());
            for ((&p, &rp), (&len, arg)) in ptrs
                .iter()
                .zip(&ref_ptrs)
                .zip(lengths.iter().zip(args))
            {
                assert_eq!(len, arg.len());
                assert_eq!((p as usize) % 64, 0, "64-byte alignment invariant");
                let padded = len.max(1).div_ceil(64) * 64;
                // SAFETY: `retained` keeps all arena slabs alive, `reference`
                // is live, and both `p` and `rp` point to `padded`-byte blocks.
                let (got_slice, ref_slice) = unsafe {
                    (
                        std::slice::from_raw_parts(p as *const u8, padded),
                        std::slice::from_raw_parts(rp as *const u8, padded),
                    )
                };
                assert_eq!(got_slice, ref_slice);
            }
        }
    }
