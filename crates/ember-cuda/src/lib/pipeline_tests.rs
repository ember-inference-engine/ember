    use super::*;

    #[test]
    fn next_free_slot_prefers_free_slots() {
        for n in [2usize, 4, 16] {
            let all_free = vec![false; n];
            for cursor in 0..n {
                assert_eq!(next_free_slot(&all_free, cursor), cursor);
            }
            // A cursor past the end wraps.
            assert_eq!(next_free_slot(&all_free, n + 1), (n + 1) % n);
        }
        assert_eq!(next_free_slot(&[true, false], 0), 1);
        assert_eq!(next_free_slot(&[false, true], 1), 0);
        assert_eq!(next_free_slot(&[true, true, false, true], 0), 2);
        assert_eq!(next_free_slot(&[true, true, false, true], 3), 2);
    }

    #[test]
    fn next_free_slot_falls_back_to_oldest() {
        for n in [2usize, 4, 16] {
            let busy = vec![true; n];
            for cursor in 0..n {
                assert_eq!(next_free_slot(&busy, cursor), cursor);
            }
        }
    }

    #[test]
    fn zero_chunk_is_refused() {
        assert!(validate_upload_chunk(0).is_err());
        assert!(validate_upload_chunk(1).is_ok());
        assert!(validate_upload_chunk(64 << 20).is_ok());
    }

    #[cfg(not(feature = "cuda"))]
    mod stub {
        use super::*;

        #[test]
        fn pinned_reports_len_pointer_and_slice() {
            let mut pinned = Pinned::new(4096).unwrap();
            assert_eq!(pinned.len(), 4096);
            assert!(!pinned.is_empty());
            assert!(!pinned.as_ptr().is_null());
            assert_eq!(pinned.as_mut_ptr(), pinned.as_ptr() as *mut u8);
            assert_eq!(pinned.as_mut_slice().len(), 4096);
            pinned.as_mut_slice()[0] = 7;
            // SAFETY: `pinned` owns a live 4096-byte allocation and byte 0 was
            // just initialized by the write above; the shared reference ends
            // before the next mutable use.
            assert_eq!(unsafe { *pinned.as_ptr() }, 7);
            let empty = Pinned::new(0).unwrap();
            assert!(empty.is_empty());
            assert_eq!(empty.len(), 0);
        }

        #[test]
        fn mapped_pinned_falls_back_to_host_memory() {
            let pinned = Pinned::new_mapped(4096).unwrap();
            assert_eq!(pinned.len(), 4096);
            assert_eq!(pinned.device_ptr().unwrap(), pinned.as_ptr() as u64);
            assert!(!pinned.as_ptr().is_null());
        }

        #[test]
        fn upload_pipeline_rejects_zero_chunk_and_accepts_slots() {
            let cuda = imp::stub_cuda();
            let error = UploadPipeline::new(&cuda, 0)
                .err()
                .expect("a zero chunk must be refused");
            assert!(error.to_string().contains("nonzero"), "{error:#}");
            assert!(UploadPipeline::new(&cuda, 1).is_ok());
            // The CLI's real chunk size, on the default slot count.
            assert!(UploadPipeline::new(&cuda, 64 << 20).is_ok());
        }

        /// End-to-end CPU smoke of the staged run uploader on the signed ABI5
        /// fixture. A tiny chunk forces several reads of one run, so the
        /// piece-clipping path is exercised, and the byte count must match the
        /// plan exactly.
        #[test]
        fn upload_stored_plan_reads_the_coalesced_runs_once() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../fixtures/packages/abi5-payload2-control.safetensors"
            );
            let pkg = ember_core::Package::open(path).unwrap();
            // The fixture publisher profile's ed25519 public key.
            let publisher = [
                234u8, 74, 108, 99, 226, 156, 82, 10, 190, 245, 80, 123, 19, 46, 197, 249, 149, 71,
                118, 174, 190, 190, 123, 146, 66, 30, 234, 105, 20, 70, 210, 44,
            ];
            pkg.authenticate_payload2(&publisher).unwrap();
            let meta = pkg.metadata().unwrap();
            let rank = ember_core::rank::plan_rank(&meta, Some(0)).unwrap();
            let payload = pkg.payload2_shared().unwrap();
            let plan = payload.stored_read_plan(&rank.load.schedule).unwrap();
            assert!(plan.logical_bytes > 0);
            assert!(plan.runs.iter().all(|run| run.bytes > 0));
            let mut reader = payload.reader().unwrap();
            let cuda = imp::stub_cuda();
            // Smaller than the fixture's logical span so one run spans several
            // chunks; the stub never copies to a device, but every staged read
            // and every piece clip still runs.
            let mut up = UploadPipeline::new(&cuda, 8).unwrap();
            let uploaded = crate::upload_stored_plan(&cuda, &plan, &mut reader, &mut up).unwrap();
            assert_eq!(uploaded, plan.stored_bytes);
            assert_eq!(reader.io_stats().requested_bytes, plan.stored_bytes);
        }
    }
