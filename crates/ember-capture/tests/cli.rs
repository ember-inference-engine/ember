use ember_capture::record::{ArgRecord, NodeRef, PackageRef, Record, FORMAT};
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "ember-capture-cli-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&path);
    path
}

fn write_record(dir: &Path, scalar: u32) {
    let record = Record {
        format: FORMAT.into(),
        created_unix: 0,
        graph: "decode8".into(),
        occurrence: 0,
        launch_index: 0,
        device: 0,
        package: PackageRef {
            path: "/tmp/pkg".into(),
            package_id: "00".into(),
            format: 6,
            rank: 0,
        },
        node: NodeRef {
            ordinal: 0,
            catalog: 0,
            module: "module-3".into(),
            module_sha256: Some("00".into()),
            function: "kernel".into(),
            entry: "kernel".into(),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
        },
        allocations: Vec::new(),
        args: vec![ArgRecord {
            index: 0,
            width: 4,
            bytes: hex::encode(scalar.to_le_bytes()),
            pointer: None,
        }],
    };
    record.save(&[], &[], dir).expect("save record");
}

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ember-capture"))
}

#[test]
fn diff_exits_zero_for_identical_and_one_for_a_difference() {
    let a = temp("a");
    let b = temp("b");
    write_record(&a, 7);
    write_record(&b, 7);
    let status = binary()
        .args(["diff", a.to_str().unwrap(), b.to_str().unwrap()])
        .status()
        .expect("run ember-capture");
    assert!(status.success(), "{status}");
    std::fs::remove_dir_all(&b).unwrap();
    write_record(&b, 8);
    let output = binary()
        .args(["diff", a.to_str().unwrap(), b.to_str().unwrap()])
        .output()
        .expect("run ember-capture");
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("DIFF"), "{text}");
    std::fs::remove_dir_all(&a).unwrap();
    std::fs::remove_dir_all(&b).unwrap();
}
