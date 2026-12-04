//! Process-level contract for the payload-2 synthetic image directory.
//!
//! Every test spawns the built `ember` binary with a private `TMPDIR`, because
//! the directory is process state: a same-process static cache holds the
//! `Payload2` view, so a normal `main` return must clean it explicitly. The
//! three shapes are the boot/exit cycle, a directory left by a dead pid, and a
//! directory whose pid is still alive.

use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/packages")
        .join(name)
}

/// A private `TMPDIR` for one test, removed when the test ends.
struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ember-payload2-lifecycle-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the private TMPDIR");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The names `temp_payload` creates, and nothing else.
fn payload_dirs(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(root)
        .expect("read the private TMPDIR")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|name| name.starts_with("ember-payload2-"))
        })
        .collect();
    found.sort();
    found
}

/// Run a child to completion, but never leave a hung server behind a test.
fn run_with_timeout(command: &mut Command, limit: Duration) -> (ExitStatus, String, String) {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn the ember binary");
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the ember child") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the ember child did not finish within {limit:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut stdout = String::new();
    let mut stderr = String::new();
    child
        .stdout
        .take()
        .expect("child stdout")
        .read_to_string(&mut stdout)
        .expect("read child stdout");
    child
        .stderr
        .take()
        .expect("child stderr")
        .read_to_string(&mut stderr)
        .expect("read child stderr");
    (status, stdout, stderr)
}

fn boot(package: &Path, root: &Path) -> (ExitStatus, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ember"));
    command
        .arg("serve")
        .arg(package)
        .arg("--publisher").arg(fixture("publisher-abi5-fixture.json"))
        .args(["--rank", "0", "--port", "0"])
        .env("TMPDIR", root);
    run_with_timeout(&mut command, Duration::from_secs(60))
}

#[test]
fn a_serve_boot_exit_cycle_leaves_no_payload_dir() {
    let root = TempRoot::new("serve-exit");
    let package = fixture("abi5-ple-spec-tp2.safetensors");
    let publisher = fixture("publisher-abi5-fixture.json");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ember"));
    command
        .arg("serve")
        .arg(&package)
        .arg("--publisher")
        .arg(&publisher)
        .arg("--rank")
        .arg("0")
        .arg("--bind")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("0")
        .env("TMPDIR", root.path());
    let (status, stdout, stderr) = run_with_timeout(&mut command, Duration::from_secs(120));
    assert!(
        stdout.contains("Admit.") || stderr.contains("Admit."),
        "the boot must open and admit the package before it exits (status {status}):\n\
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let left = payload_dirs(root.path());
    assert!(
        left.is_empty(),
        "the serve boot left payload dirs behind ({status}): {left:?}\n\
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn a_stale_dir_from_a_dead_pid_is_removed_at_start() {
    let root = TempRoot::new("stale");
    let mut dead = Command::new("sh")
        .args(["-c", "exit 0"])
        .spawn()
        .expect("spawn a process that exits");
    let pid = dead.id();
    dead.wait().expect("reap the dead pid");
    let stale = root.path().join(format!("ember-payload2-{pid}-0"));
    std::fs::create_dir_all(&stale).expect("create the stale dir");
    std::fs::write(stale.join("payload.bin"), b"stale").expect("write the stale payload");

    let (status, stdout, stderr) = boot(&fixture("abi5-ple-spec-tp2.safetensors"), root.path());
    assert!(
        stdout.contains("Admit.") || stderr.contains("Admit."),
        "serve did not admit the package ({status}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stale.exists(),
        "a directory from dead pid {pid} survived the next start"
    );
}

#[test]
fn a_stale_dir_named_with_the_sweeping_pid_is_removed_at_start() {
    let root = TempRoot::new("same-pid");
    // `exec` keeps the shell's pid, so the stale directory is named with the
    // pid of the process that performs the sweep. That is the container shape:
    // the pid is alive (it is us) but the image belongs to a dead boot.
    let script = "\
        set -eu\n\
        printf '%s\\n' \"$$\" >\"$TMPDIR/probe-pid\"\n\
        mkdir \"$TMPDIR/ember-payload2-$$-0\"\n\
        printf stale >\"$TMPDIR/ember-payload2-$$-0/payload.bin\"\n\
        exec \"$EMBER_BIN\" serve \"$PACKAGE\" --publisher \"$PUBLISHER\" --rank 0 --port 0\n";
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(script)
        .env("TMPDIR", root.path())
        .env("EMBER_BIN", env!("CARGO_BIN_EXE_ember"))
        .env("PUBLISHER", fixture("publisher-abi5-fixture.json"))
        .env("PACKAGE", fixture("abi5-ple-spec-tp2.safetensors"));
    let (status, stdout, stderr) = run_with_timeout(&mut command, Duration::from_secs(60));
    assert!(
        stdout.contains("Admit.") || stderr.contains("Admit."),
        "serve did not admit the package ({status}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let pid: u32 = std::fs::read_to_string(root.path().join("probe-pid"))
        .expect("the probe recorded the sweeping pid")
        .trim()
        .parse()
        .expect("the probe pid is a number");
    let stale = root.path().join(format!("ember-payload2-{pid}-0"));
    assert!(
        !stale.exists(),
        "a directory from a dead boot with sweeping pid {pid} survived: {stale:?}\n\
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let left = payload_dirs(root.path());
    assert!(
        left.is_empty(),
        "serve left payload dirs behind: {left:?}\n\
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn a_live_pid_dir_is_kept() {
    struct Live(Child);
    impl Drop for Live {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let root = TempRoot::new("live");
    let sleeper = Live(
        Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live process"),
    );
    let pid = sleeper.0.id();
    let live = root.path().join(format!("ember-payload2-{pid}-0"));
    std::fs::create_dir_all(&live).expect("create the live dir");
    std::fs::write(live.join("payload.bin"), b"live").expect("write the live payload");
    assert!(live.exists(), "the fixture setup must create the directory");

    let (status, stdout, stderr) = boot(&fixture("abi5-ple-spec-tp2.safetensors"), root.path());
    assert!(
        stdout.contains("Admit.") || stderr.contains("Admit."),
        "serve did not admit the package ({status}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        live.exists(),
        "a directory whose pid {pid} is still alive was removed"
    );
    drop(sleeper);
}
