//! Let a test enqueue real HTTP requests before the production collector starts.

use std::collections::BTreeMap;
use std::io;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

static GATES: Mutex<BTreeMap<u16, Weak<CohortGate>>> = Mutex::new(BTreeMap::new());

struct PendingHangup {
    client: TcpStream,
    closed: mpsc::Sender<io::Result<()>>,
}

pub(crate) struct CohortGate {
    port: u16,
    width: usize,
    queued: Mutex<usize>,
    changed: Condvar,
    hangups: Mutex<BTreeMap<SocketAddr, PendingHangup>>,
}

pub(crate) fn hold_initial_cohort(port: u16, width: usize) -> Arc<CohortGate> {
    let gate = Arc::new(CohortGate {
        port,
        width,
        queued: Mutex::new(0),
        changed: Condvar::new(),
        hangups: Mutex::new(BTreeMap::new()),
    });
    assert!(GATES
        .lock()
        .unwrap()
        .insert(port, Arc::downgrade(&gate))
        .is_none());
    gate
}

pub(super) fn for_listener(listener: &TcpListener) -> Option<Arc<CohortGate>> {
    initial_cohort(listener.local_addr().expect("test front port").port())
}

pub(crate) fn initial_cohort(port: u16) -> Option<Arc<CohortGate>> {
    GATES.lock().unwrap().get(&port)?.upgrade()
}

impl CohortGate {
    /// Send the original buffered request. The collector closes its client
    /// socket after forming the cohort, before dispatch to the ranks.
    pub(crate) fn hang_up_at_dispatch(
        &self,
        mut client: TcpStream,
        send: impl FnOnce(&mut TcpStream) -> io::Result<()>,
    ) -> io::Result<()> {
        let address = client.local_addr()?;
        let (closed, observed) = mpsc::channel();
        let hangup = PendingHangup {
            client: client.try_clone()?,
            closed,
        };
        self.hangups.lock().unwrap().insert(address, hangup);
        let result = send(&mut client).and_then(|()| {
            observed
                .recv_timeout(Duration::from_secs(30))
                .map_err(io::Error::other)?
        });
        self.hangups.lock().unwrap().remove(&address);
        result
    }

    pub(super) fn close_collected_clients(&self, wave: &[super::admission::Incoming]) {
        use super::admission::ClientStream;
        let mut hangups = self.hangups.lock().unwrap();
        for lane in wave {
            if hangups.is_empty() {
                break;
            }
            let ClientStream::Tcp(socket, ..) = &lane.stream else {
                continue;
            };
            let Ok(address) = socket.peer_addr() else {
                continue;
            };
            if let Some(PendingHangup { client, closed }) = hangups.remove(&address) {
                let _ = closed.send(client.shutdown(Shutdown::Both));
            }
        }
    }

    pub(super) fn queued(&self) {
        *self.queued.lock().unwrap() += 1;
        self.changed.notify_all();
    }

    pub(super) fn wait_for_initial_cohort(&self) {
        self.wait_for_queued_lanes(self.width);
    }

    pub(crate) fn wait_for_queued_lanes(&self, lanes: usize) {
        let (queued, _) = self
            .changed
            .wait_timeout_while(self.queued.lock().unwrap(), Duration::from_secs(30), |n| {
                *n < lanes
            })
            .unwrap();
        assert!(
            *queued >= lanes,
            "front {} queued {} of {lanes} lanes",
            self.port,
            *queued
        );
    }
}

impl Drop for CohortGate {
    fn drop(&mut self) {
        GATES.lock().unwrap().remove(&self.port);
    }
}
