//! The upload-pipeline and staging-buffer tests, moved out of `lib.rs` unchanged.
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
                "/../../fixtures/abi5-payload2-control.safetensors"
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

        #[test]
        fn large_pinned_new_uses_2mib_aligned_thp_slab_on_linux() {
            let len = LARGE_MAPPED_PIN_THRESHOLD;
            let mut pinned = Pinned::new(len).expect("64 MiB pinned slot");
            assert_eq!(pinned.len(), len);
            #[cfg(target_os = "linux")]
            assert_eq!(
                pinned.as_ptr() as usize % (2 << 20),
                0,
                "64 MiB Pinned::new upload slot must be 2 MiB aligned"
            );
            pinned.as_mut_slice()[0] = 0x5a;
            pinned.as_mut_slice()[len - 1] = 0xa5;
            assert_eq!(pinned.as_slice()[0], 0x5a);
            assert_eq!(pinned.as_slice()[len - 1], 0xa5);
        }

        #[test]
        fn copy_staged_batch_validates_bounds_and_coalesces_disjoint_destinations() {
            let cuda = imp::stub_cuda();
            let mut up = UploadPipeline::new(&cuda, 64).unwrap();
            let slot = up.stage(&cuda, 64, |buf| {
                buf.fill(0x3c);
                Ok(())
            })
            .unwrap();
            assert!(up
                .copy_staged_batch(&cuda, slot, &[(0x4000, 0, 16), (0x1000, 16, 16)])
                .is_ok());
            assert!(up.copy_staged_batch(&cuda, slot, &[]).is_ok());
            assert!(up
                .copy_staged_batch(&cuda, slot, &[(0x1000, 48, 32)])
                .is_err());
            assert!(up
                .copy_staged_batch(&cuda, 99, &[(0x1000, 0, 8)])
                .is_err());
            up.commit_staged(&cuda, slot).unwrap();
            up.finish(&cuda).unwrap();

            // Disjoint out-of-order destinations sort into one ascending batch run.
            let mut scratch = Vec::new();
            let disjoint = [(0x5000, 0, 8), (0x1000, 8, 8), (0x3000, 16, 8)];
            let ordered = crate::order_staged_copies_for_batch(&disjoint, &mut scratch);
            assert_eq!(ordered, &[(0x1000, 8, 8), (0x3000, 16, 8), (0x5000, 0, 8)]);
            let mut runs = Vec::new();
            crate::htod_batch::submit_runs(64, ordered, true, |run| {
                runs.push(run.len());
                Ok(())
            })
            .unwrap();
            assert_eq!(runs, [3]);

            // Overlapping destinations keep strict input order so last-writer wins.
            let overlapping = [(0x2000, 0, 16), (0x2008, 16, 16), (0x1000, 32, 8)];
            let kept = crate::order_staged_copies_for_batch(&overlapping, &mut scratch);
            assert_eq!(kept, &overlapping);
        }
    }
