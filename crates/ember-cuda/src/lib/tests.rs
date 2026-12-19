//! The CUDA-driver smoke tests, moved out of `lib.rs` unchanged.
    use super::*;
    use ember_core::manifest::CudaLimit;

    /// Malformed package contexts must fail in Rust before the driver is
    /// touched: on a CPU-only gate `cuInit` is the next call, so a test that
    /// reaches it would fail for the wrong reason.
    #[test]
    fn malformed_contexts_are_refused_before_any_device_work() {
        for context in [
            CudaContext {
                cache: 4,
                ..Default::default()
            },
            CudaContext {
                limits: vec![CudaLimit { id: 7, value: 1 }],
                ..Default::default()
            },
        ] {
            for error in [
                Cuda::new_configured(0, &context)
                    .err()
                    .expect("an unsupported context must be refused"),
                Cuda::new_configured_defer_stack_limit(0, &context)
                    .err()
                    .expect("an unsupported deferred-stack context must be refused"),
            ] {
                assert!(
                    error
                        .to_string()
                        .contains("unsupported CUDA context configuration"),
                    "{error:#}"
                );
            }
        }
    }
