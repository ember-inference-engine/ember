use super::dsv41::*;
use super::*;

fn synthetic_mla_page(num_tokens: usize) -> (Vec<f32>, Vec<f32>) {
    let mut c_kv = Vec::with_capacity(num_tokens * MLA_C_KV_DIM);
    let mut k_pe = Vec::with_capacity(num_tokens * MLA_K_PE_DIM);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top = (state >> 40) as f32 / ((1u32 << 24) as f32);
        top * 2.0 - 1.0
    };
    for t in 0..num_tokens {
        for d in 0..MLA_C_KV_DIM {
            let sum = next_unit() + next_unit() + next_unit();
            let channel_scale = if (d & 63) == 0 { 2.5 } else { 0.65 };
            let raw = sum * channel_scale * (1.0 + 0.01 * ((t % 7) as f32));
            c_kv.push(bf16_to_f32(f32_to_bf16_rne(raw)));
        }
        for d in 0..MLA_K_PE_DIM {
            let sum = next_unit() + next_unit();
            let raw = sum * if d < 8 { 3.0 } else { 0.8 };
            k_pe.push(bf16_to_f32(f32_to_bf16_rne(raw)));
        }
    }
    (c_kv, k_pe)
}

fn synthetic_live_dsv41_page() -> Vec<u8> {
    let mut page = Vec::with_capacity(DSV41_LIVE_PAGE_BYTES);
    let mut state = 0xCAFE_BABE_1337_4242u64;
    let mut next_unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top = (state >> 40) as f32 / ((1u32 << 24) as f32);
        top * 2.0 - 1.0
    };
    let mut vals = [0.0f32; MLA_C_KV_DIM];
    let mut rec = [0u8; DSV41_LIVE_LATENT_RECORD_BYTES];
    for (plane_idx, &plane_len) in DSV41_PLANE_BYTES.iter().enumerate() {
        if (plane_idx & 1) == 0 {
            let records = plane_len / DSV41_LIVE_LATENT_RECORD_BYTES;
            for _ in 0..records {
                for (d, slot) in vals.iter_mut().enumerate() {
                    let s = next_unit() + next_unit() + next_unit();
                    *slot = s * if (d & 63) == 0 { 2.0 } else { 0.6 };
                }
                encode_live_nvfp4_record(&vals, &mut rec).unwrap();
                page.extend_from_slice(&rec);
            }
        } else {
            for b in 0..plane_len {
                page.push(((b * 37 + plane_idx * 13) & 0xFF) as u8);
            }
        }
    }
    assert_eq!(page.len(), DSV41_LIVE_PAGE_BYTES);
    page
}

#[test]
fn e2m1_ties_to_even_and_signed_zero_match_compressed_reference() {
    // Exact IEEE-754 ties-to-even midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    assert_eq!(f32_to_e2m1_nibble(0.0), 0x00);
    assert_eq!(f32_to_e2m1_nibble(-0.0), 0x08);
    assert_eq!(f32_to_e2m1_nibble(0.25), 0x00); // even 0
    assert_eq!(f32_to_e2m1_nibble(0.75), 0x02); // even 2 (1.0)
    assert_eq!(f32_to_e2m1_nibble(1.25), 0x02); // even 2 (1.0)
    assert_eq!(f32_to_e2m1_nibble(1.75), 0x04); // even 4 (2.0)
    assert_eq!(f32_to_e2m1_nibble(2.50), 0x04); // even 4 (2.0)
    assert_eq!(f32_to_e2m1_nibble(3.50), 0x06); // even 6 (4.0)
    assert_eq!(f32_to_e2m1_nibble(5.00), 0x06); // even 6 (4.0)
    assert_eq!(f32_to_e2m1_nibble(-0.75), 0x0A); // -1.0 (even)
    assert_eq!(f32_to_e2m1_nibble(-3.50), 0x0E); // -4.0 (even)
    assert_eq!(f32_to_e2m1_nibble(5.01), 0x07); // 6.0

    // E4M3FN LUT round-trip exactness across all 127 valid non-negative codes.
    for code in 0u8..127 {
        let v = decode_e4m3fn_scale_checked(code).expect("valid E4M3FN code");
        assert_eq!(f32_to_e4m3fn_scale(v), code);
    }
    assert!(decode_e4m3fn_scale_checked(0x7F).is_err());
    assert!(decode_e4m3fn_scale_checked(0xFF).is_err());
    assert!(decode_e4m3fn_scale_checked(0x80).is_err());
}

#[test]
fn int4_ckv_bf16_kpe_preserves_lossless_kpe_and_high_ckv_cosine_and_snr() {
    let (c_kv, k_pe) = synthetic_mla_page(DSV41_PAGE_TOKENS);
    let q = measure_mla_roundtrip_quality(
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        &c_kv,
        &k_pe,
        DSV41_PAGE_TOKENS,
    )
    .expect("roundtrip Int4CkvBf16Kpe");

    assert_eq!(ColdMlaCodecProfile::Int4CkvBf16Kpe.bytes_per_token(), 416);
    assert!(q.compression_ratio_vs_bf16 > 2.75);
    assert_eq!(q.k_pe_max_abs_err, 0.0);
    assert!((q.k_pe_cosine_similarity - 1.0).abs() < 1e-12);
    assert!(
        q.c_kv_cosine_similarity >= 0.990,
        "c_kv cosine {} below 0.990 gate",
        q.c_kv_cosine_similarity
    );
    assert!(
        q.c_kv_snr_db >= 18.0,
        "c_kv SNR {:.2} dB below 18 dB gate",
        q.c_kv_snr_db
    );
}

#[test]
fn int4_ckv_int8_kpe_achieves_3_2x_compression_with_over_0_9999_kpe_cosine() {
    let (c_kv, k_pe) = synthetic_mla_page(DSV41_PAGE_TOKENS);
    let q = measure_mla_roundtrip_quality(
        ColdMlaCodecProfile::Int4CkvInt8Kpe,
        &c_kv,
        &k_pe,
        DSV41_PAGE_TOKENS,
    )
    .expect("roundtrip Int4CkvInt8Kpe");

    assert_eq!(ColdMlaCodecProfile::Int4CkvInt8Kpe.bytes_per_token(), 360);
    assert!((q.compression_ratio_vs_bf16 - 3.2).abs() < 1e-9);
    assert!(q.k_pe_cosine_similarity >= 0.9999);
    assert!(q.c_kv_cosine_similarity >= 0.990);
}

#[test]
fn dsv41_live_113920b_page_compacts_latents_with_exact_zero_level_and_bit_exact_indexer() {
    assert_eq!(DSV41_PLANE_BYTES.iter().sum::<usize>(), 113_920);
    assert_eq!(DSV41_LIVE_PAGE_BYTES, 113_920);
    assert_eq!(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3.page_bytes(),
        88_320
    );
    assert_eq!(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2.page_bytes(),
        67_840
    );

    let live_page = synthetic_live_dsv41_page();

    let q3 = measure_dsv41_page_quality(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3,
        &live_page,
    )
    .expect("DSV4.1 mid-tread INT3 cold roundtrip");
    assert!(q3.indexer_bit_exact);
    assert!(q3.compression_ratio_vs_live_nvfp4 > 1.28);
    assert!(
        q3.latent_cosine_similarity >= 0.960,
        "INT3 latent cosine {} below 0.960 gate",
        q3.latent_cosine_similarity
    );

    let q2 = measure_dsv41_page_quality(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2,
        &live_page,
    )
    .expect("DSV4.1 mid-tread ternary INT2 cold roundtrip");
    assert!(q2.indexer_bit_exact);
    assert!(q2.compression_ratio_vs_live_nvfp4 > 1.67);
    assert!(
        q2.latent_cosine_similarity >= 0.85,
        "INT2 latent cosine {} below 0.85 gate",
        q2.latent_cosine_similarity
    );
    assert!(q3.latent_cosine_similarity > q2.latent_cosine_similarity);

    // Mid-tread exact-zero preservation inside a non-zero group (zero bias on silent dims).
    let mut sparse_page = vec![0u8; DSV41_LIVE_PAGE_BYTES];
    let mut rec_vals = [0.0f32; MLA_C_KV_DIM];
    rec_vals[0] = 3.0;
    rec_vals[1] = -3.0;
    // dims 2..32 are strictly 0.0 inside the same non-zero group 0.
    encode_live_nvfp4_record(
        &rec_vals,
        &mut sparse_page[..DSV41_LIVE_LATENT_RECORD_BYTES],
    )
    .unwrap();
    for profile in [
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3,
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2,
    ] {
        let cold = compact_dsv41_page(profile, &sparse_page).unwrap();
        let restored = expand_dsv41_page(profile, &cold).unwrap();
        let mut out_vals = [0.0f32; MLA_C_KV_DIM];
        decode_live_nvfp4_record(&restored[..DSV41_LIVE_LATENT_RECORD_BYTES], &mut out_vals)
            .unwrap();
        assert!(out_vals[2..32].iter().all(|&v| v == 0.0));
    }
}

#[test]
fn dsv41_single_box_4x_rtx_pro_6000_fleet_budget_matches_live_v040_and_scales_to_550m() {
    let v040_gddr7_pages = 73_249 + 3 * 80_539;
    assert_eq!(v040_gddr7_pages, 314_866);
    let v040_host_vmm_bytes = 4 * 272_839u64 * (DSV41_LIVE_PAGE_BYTES as u64);

    let same_ram_i2 = project_dsv41_cold_vmm_budget(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2,
        v040_host_vmm_bytes,
        v040_gddr7_pages,
        27.0,
    );
    assert!(same_ram_i2.fleet_total_live_tokens > 274_000_000);
    assert!(same_ram_i2.pcie_page_transfer_us < same_ram_i2.live_pcie_page_transfer_us / 1.67);

    let expanded_ram_i2 = project_dsv41_cold_vmm_budget(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2,
        256u64 << 30,
        v040_gddr7_pages,
        27.0,
    );
    assert!(expanded_ram_i2.fleet_total_live_tokens > 550_000_000);
}

#[test]
fn fail_closed_on_corrupted_non_finite_scales_and_token_count_overflow() {
    // 1. Non-finite BF16 c_kv scale (0x7FC0 = NaN, 0x7F80 = +Inf) fails closed on decode.
    let mut bad_buf = vec![0u8; ColdMlaCodecProfile::Int4CkvBf16Kpe.bytes_per_token()];
    bad_buf[0..2].copy_from_slice(&0x7FC0u16.to_le_bytes());
    let mut out_c = vec![0.0f32; MLA_C_KV_DIM];
    let mut out_k = vec![0.0f32; MLA_K_PE_DIM];
    assert!(decode_mla_token(
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        &bad_buf,
        &mut out_c,
        &mut out_k
    )
    .is_err());

    bad_buf[0..2].copy_from_slice(&0x7F80u16.to_le_bytes());
    assert!(decode_mla_token(
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        &bad_buf,
        &mut out_c,
        &mut out_k
    )
    .is_err());

    // 2. Corrupted E4M3FN NaN scale (0x7F) in DSV4.1 live or cold page fails closed.
    let mut bad_live = vec![0u8; DSV41_LIVE_PAGE_BYTES];
    bad_live[256] = 0x7F;
    assert!(
        compact_dsv41_page(Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3, &bad_live).is_err()
    );

    let mut bad_cold = vec![0u8; Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3.page_bytes()];
    bad_cold[0] = 0x7F;
    assert!(
        expand_dsv41_page(Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3, &bad_cold).is_err()
    );

    // 3. Overflowing num_tokens returns typed Error::Format instead of panicking.
    assert!(encode_mla_page(ColdMlaCodecProfile::Int4CkvBf16Kpe, &[], &[], usize::MAX).is_err());
    assert!(decode_mla_page(ColdMlaCodecProfile::Int4CkvBf16Kpe, &[], usize::MAX).is_err());
}

#[test]
fn zero_vectors_and_non_finite_values_encode_and_decode_cleanly() {
    let zero_c = vec![0.0f32; MLA_C_KV_DIM];
    let zero_k = vec![0.0f32; MLA_K_PE_DIM];
    for profile in [
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        ColdMlaCodecProfile::Int4CkvInt8Kpe,
    ] {
        let enc = encode_mla_page(profile, &zero_c, &zero_k, 1).unwrap();
        let (dc, dk) = decode_mla_page(profile, &enc, 1).unwrap();
        assert!(dc.iter().all(|&v| v == 0.0));
        assert!(dk.iter().all(|&v| v == 0.0));
    }

    let mut bad_c = vec![0.5f32; MLA_C_KV_DIM];
    bad_c[0] = f32::NAN;
    bad_c[1] = f32::INFINITY;
    let enc = encode_mla_page(ColdMlaCodecProfile::Int4CkvBf16Kpe, &bad_c, &zero_k, 1).unwrap();
    let (dc, _) = decode_mla_page(ColdMlaCodecProfile::Int4CkvBf16Kpe, &enc, 1).unwrap();
    assert!(dc.iter().all(|v| v.is_finite()));
    assert_eq!(dc[0], 0.0);
    assert_eq!(dc[1], 0.0);
}

#[test]
fn shape_mismatches_return_typed_format_errors() {
    let mut dst = vec![0u8; 416];
    assert!(encode_mla_token(
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        &[0.0; 10],
        &[0.0; MLA_K_PE_DIM],
        &mut dst
    )
    .is_err());
    assert!(encode_mla_token(
        ColdMlaCodecProfile::Int4CkvBf16Kpe,
        &[0.0; MLA_C_KV_DIM],
        &[0.0; MLA_K_PE_DIM],
        &mut dst[..100]
    )
    .is_err());
    assert!(compact_dsv41_page(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2,
        &[0u8; 1024]
    )
    .is_err());
    assert!(expand_dsv41_page(
        Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3,
        &[0u8; 1024]
    )
    .is_err());
}
