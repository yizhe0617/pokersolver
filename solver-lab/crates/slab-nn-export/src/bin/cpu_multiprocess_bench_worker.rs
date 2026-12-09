use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use serde_json::Value;
use slab_cfr::SlabGame;
use slab_core::Range;
use slab_nn_export::{
    append_pair, extract_training_pair, forward_sparse_fractional_weights_v2_orbit,
    mask_unreached_targets, sample_turn_gpu_weight_batch_seeded_indist_retry,
    turn_sampler_tree_config, validate_zero_sum_target, TrainingPair,
    REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
};
use slab_tree::action_tree::ActionTree;

const SLOTS: usize = 16;
const ITERS: u32 = 2_000;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn value_hash(values: impl Iterator<Item = f32>) -> String {
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    format!("fnv1a64:{:016x}", fnv1a64(&bytes))
}

fn x_hash(pair: &TrainingPair) -> String {
    value_hash(pair.x.iter().copied())
}

fn y_hash(pair: &TrainingPair) -> String {
    value_hash(pair.y_oop.iter().chain(&pair.y_ip).copied())
}

fn zero_sum_gap(pair: &TrainingPair) -> f64 {
    pair.x[..1326]
        .iter()
        .zip(&pair.y_oop)
        .chain(pair.x[1326..2652].iter().zip(&pair.y_ip))
        .map(|(x, y)| *x as f64 * *y as f64)
        .sum::<f64>()
        .abs()
}

fn finite_and_masked(pair: &TrainingPair) -> bool {
    pair.x
        .iter()
        .chain(&pair.y_oop)
        .chain(&pair.y_ip)
        .all(|value| value.is_finite())
        && pair.x[..1326]
            .iter()
            .zip(&pair.y_oop)
            .chain(pair.x[1326..2652].iter().zip(&pair.y_ip))
            .all(|(x, y)| *x != 0.0 || y.to_bits() == 0)
}

fn arg(args: &[String], name: &str) -> Result<String, String> {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
        .ok_or_else(|| format!("missing argument {name}"))
}

fn write_progress(
    path: &PathBuf,
    batch_start: usize,
    batch_count: usize,
    batch_index: Option<usize>,
    slot: Option<usize>,
    records_completed: usize,
    phase: &str,
) -> Result<(), String> {
    let progress = serde_json::json!({
        "schema": "slab-nn-export/cpu-multiprocess-worker-progress-v1",
        "pid": std::process::id(),
        "batch_start": batch_start,
        "batch_count": batch_count,
        "batch_index": batch_index,
        "slot": slot,
        "records_completed": records_completed,
        "phase": phase,
    });
    std::fs::write(
        path,
        serde_json::to_vec_pretty(&progress)
            .map_err(|error| format!("serialize progress failed: {error}"))?,
    )
    .map_err(|error| format!("write progress failed: {error}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let input_path = PathBuf::from(arg(&args, "--input")?);
    let output_prefix = PathBuf::from(arg(&args, "--output")?);
    let batch_start: usize = arg(&args, "--batch-start")?
        .parse()
        .map_err(|error| format!("invalid batch start: {error}"))?;
    let batch_count: usize = arg(&args, "--batch-count")?
        .parse()
        .map_err(|error| format!("invalid batch count: {error}"))?;
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(&input_path).map_err(|error| format!("read input failed: {error}"))?,
    )
    .map_err(|error| format!("parse input failed: {error}"))?;
    let batches = manifest["batches"]
        .as_array()
        .ok_or_else(|| "input manifest has no batches".to_string())?;
    if batch_start + batch_count > 4 || batches.len() < 4 {
        return Err("input must contain the first four canary batches".to_string());
    }
    let broad: Range = "22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,87s,76s,65s,54s,A9o+,KTo+,QJo"
        .parse()
        .map_err(|error| format!("parse benchmark range failed: {error}"))?;
    let ranges = vec![broad];
    let tree_config = turn_sampler_tree_config();
    let mut writer = BufWriter::new(
        File::create(output_prefix.with_extension("bin"))
            .map_err(|error| format!("create output failed: {error}"))?,
    );
    let mut records = Vec::with_capacity(batch_count * SLOTS);
    let progress_path = output_prefix.with_extension("progress.json");
    write_progress(
        &progress_path,
        batch_start,
        batch_count,
        None,
        None,
        0,
        "started",
    )?;

    for batch_index in batch_start..batch_start + batch_count {
        let batch = &batches[batch_index];
        let seed = batch["seed"]
            .as_u64()
            .ok_or_else(|| "batch seed missing".to_string())?;
        let requested_index = batch["requested_index"]
            .as_u64()
            .ok_or_else(|| "batch requested_index missing".to_string())?;
        let expected_index = batch["accepted_index"]
            .as_u64()
            .ok_or_else(|| "batch accepted_index missing".to_string())?;
        let expected_x = batch["x_hashes"]
            .as_array()
            .ok_or_else(|| "batch x_hashes missing".to_string())?;
        if expected_x.len() != SLOTS {
            return Err(format!("batch {batch_index} does not contain 16 X hashes"));
        }
        let (actual_index, next_index, template, _) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed,
                requested_index,
                SLOTS,
                &tree_config,
                &ranges,
                64,
            )?;
        if actual_index != expected_index || next_index != actual_index + SLOTS as u64 {
            return Err(format!(
                "batch {batch_index} cursor mismatch: expected {expected_index}, got {actual_index}"
            ));
        }

        for slot in 0..SLOTS {
            let mut game = SlabGame::new(
                template.card_config.clone(),
                ActionTree::new(template.tree_config.clone())
                    .map_err(|error| format!("build action tree failed: {error}"))?,
            )
            .map_err(|error| format!("build game failed: {error}"))?;
            let weights = forward_sparse_fractional_weights_v2_orbit(
                &game,
                seed,
                actual_index + slot as u64,
            )?;
            game.set_initial_weights(weights)
                .map_err(|error| format!("set CPU weights failed: {error}"))?;
            game.solve(ITERS, 0.0);
            let mut pair = extract_training_pair(&mut game);
            mask_unreached_targets(&mut pair);
            validate_zero_sum_target(&pair, 1e-5)?;
            if !finite_and_masked(&pair) {
                return Err(format!(
                    "batch {batch_index} slot {slot} finite/mask gate failed"
                ));
            }
            let actual_x_hash = x_hash(&pair);
            let expected_x_hash = expected_x[slot]
                .as_str()
                .ok_or_else(|| "X hash is not a string".to_string())?;
            if actual_x_hash != expected_x_hash {
                return Err(format!(
                    "batch {batch_index} slot {slot} X mismatch: expected {expected_x_hash}, got {actual_x_hash}"
                ));
            }
            let gap = zero_sum_gap(&pair);
            if gap > 1e-5 {
                return Err(format!(
                    "batch {batch_index} slot {slot} zero-sum gap {gap}"
                ));
            }
            append_pair(&mut writer, &pair)
                .map_err(|error| format!("write record failed: {error}"))?;
            records.push(serde_json::json!({
                "batch": batch_index,
                "slot": slot,
                "seed": seed,
                "index": actual_index + slot as u64,
                "reach_mode": REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
                "x_hash": actual_x_hash,
                "y_hash": y_hash(&pair),
                "zero_sum_gap": gap,
                "finite": true,
                "unreachable_y_bit_zero": true,
            }));
            write_progress(
                &progress_path,
                batch_start,
                batch_count,
                Some(batch_index),
                Some(slot),
                records.len(),
                "solving",
            )?;
        }
    }
    writer
        .flush()
        .map_err(|error| format!("flush output failed: {error}"))?;
    writer
        .get_ref()
        .sync_all()
        .map_err(|error| format!("sync output failed: {error}"))?;
    let json = serde_json::json!({
        "schema": "slab-nn-export/cpu-multiprocess-worker-v1",
        "input": input_path,
        "batch_start": batch_start,
        "batch_count": batch_count,
        "records": records,
    });
    std::fs::write(
        output_prefix.with_extension("json"),
        serde_json::to_vec_pretty(&json)
            .map_err(|error| format!("serialize output failed: {error}"))?,
    )
    .map_err(|error| format!("write metadata failed: {error}"))?;
    write_progress(
        &progress_path,
        batch_start,
        batch_count,
        None,
        None,
        records.len(),
        "completed",
    )?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("cpu benchmark worker failed: {error}");
        std::process::exit(1);
    }
}
