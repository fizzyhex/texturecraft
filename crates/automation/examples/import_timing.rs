//! Times an import as the desktop app runs it, its graphs on the GPU and without the saved render cache. The graph
//! renders' times go to <LOG>, and each node the CPU evaluated to <LOG>.spp-graph-cpu.jsonl beside it.
//!
//! `cargo run --release -p texturecraft-automation --example import_timing -- <project file> <LOG> [--cpu] [--prints]`
//!
//! `--prints` also gives a fingerprint of each painted layer, mask and graph render, to compare two builds.

use std::time::Instant;

use texturecraft_automation::headless::{Filesystem, Headless};
use texturecraft_engine::core::StableHash;
use texturecraft_engine::import_cmds::{ImportProgress, ImportTask};
use texturecraft_engine::texel::TileImage;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [file, log, flags @ ..] = args.as_slice() else { return Err("usage: import_timing <project file> <LOG> [--cpu] [--prints]".into()) };
    texturecraft_engine::log::set_performance_log_path(log.into());

    let mut headless = Headless::new(Headless::default_session()?, Filesystem::TrustedLocal);
    let adapter = if flags.iter().any(|f| f == "--cpu") { None } else { headless.cook_graphs_on_gpu().map(str::to_owned) };
    let accelerator = headless.into_session().doc.graphs.accelerator();
    let task = ImportTask::from_params(&serde_json::json!({"path": file, "measure": false}))?.with_graph_accelerator(accelerator);

    let start = Instant::now();
    let output = task.run(&ImportProgress::with_live_log("project"))?;
    println!("{:.2} s, graphs on {}", start.elapsed().as_secs_f64(), adapter.as_deref().unwrap_or("the CPU"));
    if flags.iter().any(|f| f == "--prints") {
        let doc = &output.session().doc;
        let mut prints: Vec<String> = doc.pixels.layers.iter().map(|((id, channel), image)| format!("layer {id:?} {channel:?} {}", print(image))).collect();
        prints.extend(doc.pixels.masks.iter().map(|(id, image)| format!("mask {id:?} {}", print(image))));
        for (key, cooked) in doc.graphs.used_cooks() {
            prints.extend(cooked.outputs.iter().map(|(name, image)| format!("graph {key} {name} {}", print(image))));
        }
        prints.sort();
        prints.iter().for_each(|line| println!("{line}"));
    }
    Ok(())
}

fn print(image: &TileImage) -> String {
    let mut hash = StableHash::new();
    hash.u64(u64::from(image.width())).u64(u64::from(image.height()));
    for (x, y) in image.allocated() {
        hash.u64(u64::from(x)).u64(u64::from(y));
        image.tile(x, y).unwrap_or_default().iter().for_each(|v| {
            hash.u64(u64::from(*v));
        });
    }
    format!("{:032x}", hash.finish())
}
