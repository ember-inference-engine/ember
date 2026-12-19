//! Boot args, GPU/peer parsing, `run_rank_body` and `start_front`; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// TCP listen backlog for public and internal serving sockets.
///
/// Rust's `TcpListener::bind` hardcodes a backlog of 128 on Unix, which drops
/// SYNs during C256/C512 connection bursts (512 simultaneous public clients or
/// 128 internal rank connects) and triggers 1–3 s TCP SYN-retransmit TTFT
/// spikes. Passing 4,096 asks the kernel for up to `net.core.somaxconn`.
#[cfg(unix)]
const SERVING_LISTEN_BACKLOG: libc::c_int = 4096;

/// Bind one Unix TCP listener with an explicit listen backlog.
#[cfg(unix)]
fn bind_unix_listener_with_backlog(
    addr: std::net::SocketAddr,
    backlog: libc::c_int,
) -> std::io::Result<std::net::TcpListener> {
    use std::os::fd::FromRawFd;

    struct FdGuard(libc::c_int);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: `self.0` is an owned file descriptor not yet transferred.
                unsafe {
                    libc::close(self.0);
                }
            }
        }
    }

    let domain = match addr {
        std::net::SocketAddr::V4(_) => libc::AF_INET,
        std::net::SocketAddr::V6(_) => libc::AF_INET6,
    };
    #[cfg(target_os = "linux")]
    let sock_type = libc::SOCK_STREAM | libc::SOCK_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let sock_type = libc::SOCK_STREAM;

    // SAFETY: standard POSIX socket creation; return value checked immediately.
    let fd = unsafe { libc::socket(domain, sock_type, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut guard = FdGuard(fd);

    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: `fd` is a valid open socket descriptor.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }

    let one: libc::c_int = 1;
    // SAFETY: `fd` is a valid socket; `one` lives for the duration of the call.
    if unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            (&raw const one).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error());
    }

    let bind_rc = match addr {
        std::net::SocketAddr::V4(v4) => {
            // SAFETY: zero-initializing a C POD sockaddr_in is valid on Unix.
            let mut sin: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            sin.sin_family = libc::AF_INET as libc::sa_family_t;
            sin.sin_port = v4.port().to_be();
            sin.sin_addr = libc::in_addr {
                s_addr: u32::from_ne_bytes(v4.ip().octets()),
            };
            // SAFETY: `sin` matches `AF_INET` and its exact byte size.
            unsafe {
                libc::bind(
                    fd,
                    (&raw const sin).cast::<libc::sockaddr>(),
                    std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                )
            }
        }
        std::net::SocketAddr::V6(v6) => {
            // SAFETY: zero-initializing a C POD sockaddr_in6 is valid on Unix.
            let mut sin6: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
            sin6.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            sin6.sin6_port = v6.port().to_be();
            sin6.sin6_flowinfo = v6.flowinfo();
            sin6.sin6_addr = libc::in6_addr {
                s6_addr: v6.ip().octets(),
            };
            sin6.sin6_scope_id = v6.scope_id();
            // SAFETY: `sin6` matches `AF_INET6` and its exact byte size.
            unsafe {
                libc::bind(
                    fd,
                    (&raw const sin6).cast::<libc::sockaddr>(),
                    std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
                )
            }
        }
    };
    if bind_rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a bound stream socket.
    if unsafe { libc::listen(fd, backlog) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    guard.0 = -1;
    // SAFETY: `fd` is a valid listening TCP socket whose ownership transfers here.
    Ok(unsafe { std::net::TcpListener::from_raw_fd(fd) })
}

/// Bind one serving listener.
///
/// A requested port already in use (EADDRINUSE) is a deterministic
/// configuration refusal: the same command cannot work until the other
/// process is gone or the port changes. Any other bind refusal is classified
/// the same way — the address is part of the command.
pub(crate) fn bind_serving_listener(bind: &str, port: u16) -> Result<std::net::TcpListener> {
    #[cfg(unix)]
    {
        use std::net::ToSocketAddrs;
        let addrs = (bind, port).to_socket_addrs().map_err(|error| {
            crate::serve::config_refusal(format!("binding {bind}:{port}: {error}"))
        })?;
        let mut last_err = None;
        for addr in addrs {
            match bind_unix_listener_with_backlog(addr, SERVING_LISTEN_BACKLOG) {
                Ok(listener) => return Ok(listener),
                Err(error) => last_err = Some(error),
            }
        }
        let error = last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "could not resolve to any addresses",
            )
        });
        Err(crate::serve::config_refusal(format!(
            "binding {bind}:{port}: {error}"
        )))
    }
    #[cfg(not(unix))]
    {
        std::net::TcpListener::bind((bind, port)).map_err(|error| {
            crate::serve::config_refusal(format!("binding {bind}:{port}: {error}"))
        })
    }
}

#[cfg(test)]
mod bind_tests {
    use super::bind_serving_listener;
    use crate::serve::ConfigRefusal;

    /// Port in use is the port family's configuration refusal: the same
    /// command cannot succeed while the first listener lives.
    #[test]
    fn a_port_in_use_is_a_config_refusal() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind the holder");
        let port = held.local_addr().expect("address").port();
        let error = bind_serving_listener("127.0.0.1", port)
            .expect_err("a second bind on the same port is refused");
        assert!(
            error.downcast_ref::<ConfigRefusal>().is_some(),
            "port in use is configuration, not a transient boot failure: {error:#}"
        );
        drop(held);
        bind_serving_listener("127.0.0.1", port).expect("the port is free again");
    }

    #[test]
    fn listener_handles_burst_above_legacy_128_backlog() {
        let listener = bind_serving_listener("127.0.0.1", 0).expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let mut clients = Vec::with_capacity(192);
        for _ in 0..192 {
            clients.push(std::net::TcpStream::connect(addr).expect("connect burst"));
        }
        for _ in 0..192 {
            let (_stream, _) = listener.accept().expect("accept burst");
        }
        drop(clients);
    }
}

/// Parse `--gpus`: a comma-separated device list in rank order.
///
/// The list is the rank order, not a pool: rank `r` is device `list[r]`. A
/// duplicate, a non-numeric entry or a world outside `2..=MAX_BOOT_DEGREE` is a
/// typed refusal before any context exists.
pub(crate) fn parse_gpu_list(text: &str) -> Result<Vec<i32>> {
    let mut devices = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let device: i32 = part.parse().map_err(|_| {
            crate::serve::config_refusal_message(format!("--gpus {part:?} is not a device ordinal"))
        })?;
        if devices.contains(&device) {
            return Err(crate::serve::config_refusal_message(format!(
                "--gpus names device {device} more than once"
            )));
        }
        devices.push(device);
    }
    if !(1..=ember_core::rank::MAX_BOOT_DEGREE).contains(&devices.len()) {
        return Err(crate::serve::config_refusal_message(format!(
            "--gpus needs 1..={} device ordinals (one per rank; one device is the \
             single-5090 continuous-admission front); {} given",
            ember_core::rank::MAX_BOOT_DEGREE,
            devices.len()
        )));
    }
    Ok(devices)
}

#[cfg(test)]
mod gpu_list_tests {
    use super::parse_gpu_list;

    /// A one-device list is the single-5090 front for continuous admission;
    /// duplicate ordinals and an empty list stay refused as configuration.
    #[test]
    fn a_one_device_gpu_list_is_a_valid_world_front() {
        assert_eq!(parse_gpu_list("0").unwrap(), vec![0]);
        let too_many = (0..=ember_core::rank::MAX_BOOT_DEGREE)
            .map(|device| device.to_string())
            .collect::<Vec<_>>()
            .join(",");
        for bad in ["0,0", "", "x", too_many.as_str()] {
            let error = parse_gpu_list(bad).expect_err("a bad --gpus list is refused");
            assert!(
                error
                    .downcast_ref::<crate::serve::ConfigRefusal>()
                    .is_some(),
                "{bad}: a bad --gpus list is configuration: {error:#}"
            );
        }
    }
}

#[cfg(test)]
mod deferred_reply_tests {
    use super::NetConn;
    use crate::serve::tests::assert_no_bytes;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    /// One loopback connection: the server end is wrapped in a `NetConn`, the
    /// client end is where the bytes are (or are not) observed.
    fn pair() -> (NetConn, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        (NetConn::new_deferred(server), client)
    }

    /// A refusal held for the confirmation writes nothing until the world
    /// decides; releasing it sends the exact HTTP response.
    #[test]
    fn a_deferred_refusal_sends_nothing_until_released() {
        let (mut conn, mut client) = pair();
        conn.reply(
            "503 Service Unavailable",
            "{\"error\":\"snapshot_capacity\"}",
        );
        assert_no_bytes(&mut client);
        conn.release_deferred();
        drop(conn);
        let mut body = Vec::new();
        client
            .read_to_end(&mut body)
            .expect("the released response");
        let text = String::from_utf8(body).expect("utf8 response");
        assert!(text.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(text.ends_with("{\"error\":\"snapshot_capacity\"}"));
    }

    /// A retried lane discards its buffered refusal and takes the stream back
    /// without sending a byte; the next admission owns the same connection.
    #[test]
    fn a_retried_refusal_is_discarded_and_the_stream_returns() {
        let (mut conn, mut client) = pair();
        conn.write_error("503 Service Unavailable", "{\"error\":\"page_lease_busy\"}");
        conn.write_all(b"second write is buffered too")
            .expect("buffer");
        let mut stream = conn.into_stream();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            .expect("write");
        drop(stream);
        let mut body = Vec::new();
        client.read_to_end(&mut body).expect("the retried response");
        let text = String::from_utf8(body).expect("utf8 response");
        assert!(text.starts_with("HTTP/1.1 200 OK"));
        assert!(
            !text.contains("snapshot"),
            "the discarded refusal never reached the client"
        );
        assert!(
            !text.contains("second write"),
            "buffered bytes were discarded"
        );
    }

    /// The SSE header a streaming join stages before the world confirms is
    /// buffered like any other response.
    #[test]
    fn a_deferred_sse_header_is_buffered_until_the_lane_is_admitted() {
        let (mut conn, mut client) = pair();
        conn.begin_sse().expect("buffer the SSE header");
        assert_no_bytes(&mut client);
        conn.release_deferred();
        drop(conn);
        let mut body = Vec::new();
        client.read_to_end(&mut body).expect("the released header");
        let text = String::from_utf8(body).expect("utf8 response");
        assert!(text.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    }
}

/// Parse repeated `--peer` entries into one ranked boot table.
///
/// A bare `HOST:PORT` is the two-rank shorthand (the single other rank); a
/// `RANK=HOST:PORT` entry names that peer explicitly and may be repeated for
/// an N-rank world. Mixing the two forms, naming more than one bare address,
/// or a malformed rank/address is a typed refusal raised before any listener
/// binds or package bytes are read.
pub(crate) fn parse_peer_options(
    peer: &[String],
    bind: std::net::SocketAddr,
    timeout_ms: u64,
) -> Result<ember_core::rank::RankBootOptions> {
    use ember_core::rank::transport::RankEndpoint;

    let mut shorthand: Option<std::net::SocketAddr> = None;
    let mut ranked: Vec<RankEndpoint> = Vec::new();
    for raw in peer {
        let spec = raw.trim();
        if spec.is_empty() {
            anyhow::bail!("--peer is empty; pass <host:port> or <rank>=<host:port>");
        }
        match spec.split_once('=') {
            Some((rank_text, addr_text)) => {
                let rank: usize = rank_text.trim().parse().map_err(|_| {
                    anyhow::anyhow!(
                        "--peer {spec:?}: {:?} is not a rank index (expected <rank>=<host:port>)",
                        rank_text.trim()
                    )
                })?;
                let addr: std::net::SocketAddr = addr_text.trim().parse().map_err(|_| {
                    anyhow::anyhow!(
                        "--peer {spec:?}: {:?} is not a socket address (expected <rank>=<host:port>)",
                        addr_text.trim()
                    )
                })?;
                ranked.push(RankEndpoint::new(rank, addr));
            }
            None => {
                if shorthand.is_some() {
                    anyhow::bail!(
                        "--peer names more than one bare address; a bare address is the \
                         two-rank shorthand. Pass one <rank>=<host:port> per peer for an \
                         N-rank boot"
                    );
                }
                let addr: std::net::SocketAddr = spec.parse().map_err(|_| {
                    anyhow::anyhow!("--peer {spec:?} is neither <host:port> nor <rank>=<host:port>")
                })?;
                shorthand = Some(addr);
            }
        }
    }
    if shorthand.is_some() && !ranked.is_empty() {
        anyhow::bail!(
            "--peer mixes a bare two-rank address with explicit ranked peers; \
             use only <rank>=<host:port> entries for an N-rank boot"
        );
    }
    Ok(ember_core::rank::RankBootOptions {
        bind,
        peer: shorthand,
        peers: ranked,
        timeout: std::time::Duration::from_millis(timeout_ms),
    })
}

#[cfg(test)]
mod peer_spec_tests {
    use super::parse_peer_options;

    fn specs(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| (*entry).to_owned()).collect()
    }

    fn bind() -> std::net::SocketAddr {
        "127.0.0.1:5000".parse().unwrap()
    }

    #[test]
    fn a_bare_address_is_the_two_rank_shorthand() {
        let options = parse_peer_options(&specs(&["127.0.0.1:5001"]), bind(), 1_500).unwrap();
        assert_eq!(options.bind, bind());
        assert_eq!(options.peer, Some("127.0.0.1:5001".parse().unwrap()));
        assert!(options.peers.is_empty());
        assert_eq!(options.timeout, std::time::Duration::from_millis(1_500));
    }

    #[test]
    fn ranked_peers_repeat_for_an_n_rank_world() {
        let options = parse_peer_options(
            &specs(&["1=127.0.0.1:5001", "3=127.0.0.1:5003", "2=127.0.0.1:5002"]),
            bind(),
            10,
        )
        .unwrap();
        assert_eq!(options.peer, None);
        assert_eq!(
            options
                .peers
                .iter()
                .map(|peer| (peer.rank, peer.addr))
                .collect::<Vec<_>>(),
            [
                (1, "127.0.0.1:5001".parse().unwrap()),
                (3, "127.0.0.1:5003".parse().unwrap()),
                (2, "127.0.0.1:5002".parse().unwrap()),
            ]
        );
    }

    #[test]
    fn malformed_peer_forms_are_typed_refusals() {
        let two_bare =
            parse_peer_options(&specs(&["127.0.0.1:5001", "127.0.0.1:5002"]), bind(), 10)
                .unwrap_err()
                .to_string();
        assert!(
            two_bare.contains("more than one bare address"),
            "{two_bare}"
        );

        let mixed = parse_peer_options(&specs(&["127.0.0.1:5001", "2=127.0.0.1:5002"]), bind(), 10)
            .unwrap_err()
            .to_string();
        assert!(mixed.contains("mixes a bare two-rank address"), "{mixed}");

        let bad_rank = parse_peer_options(&specs(&["x=127.0.0.1:5001"]), bind(), 10)
            .unwrap_err()
            .to_string();
        assert!(bad_rank.contains("is not a rank index"), "{bad_rank}");

        let bad_addr = parse_peer_options(&specs(&["2=not-an-address"]), bind(), 10)
            .unwrap_err()
            .to_string();
        assert!(bad_addr.contains("is not a socket address"), "{bad_addr}");

        let bare = parse_peer_options(&specs(&["not-an-address"]), bind(), 10)
            .unwrap_err()
            .to_string();
        assert!(bare.contains("neither <host:port> nor"), "{bare}");
    }
}

/// The kernel-visible name of rank `rank`'s driver thread.
///
/// `/proc/<pid>/task/<tid>/comm` is the only stable join between a rank's
/// CPU use and its launch-gate position: the four `--gpus` rank drivers are
/// `thread::scope` children with no other identity, while the Engram workers
/// already carry `engram-<layer>-mailbox`. A host sample uses this name to
/// pick one rank for `perf stat` (`tools/host-placement`).
pub(crate) fn rank_thread_name(rank: usize) -> String {
    format!("ember-rank-{rank}")
}

/// Spawn one rank's driver on `scope` under [`rank_thread_name`], lowering
/// Linux kernel timer slack to 1 ns so rank sync waits avoid 50 us wake stalls.
pub(crate) fn spawn_rank<'scope, 'env, T>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    rank: usize,
    body: impl FnOnce() -> T + Send + 'scope,
) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, T>>
where
    T: Send + 'scope,
{
    std::thread::Builder::new()
        .name(rank_thread_name(rank))
        .spawn_scoped(scope, move || {
            crate::engram_delivery::tighten_worker_timer_slack();
            body()
        })
}

/// Run one rank's device body, converting a panic into the world abort every
/// rank already handles.
///
/// The rank servers are `thread::scope` children: a panic in one re-panics the
/// parent when the scope joins, which is how the boot-2 index-after-removal
/// panic exited the process with status 101 instead of reporting the failing
/// rank. A rank owns one device; its failure is a world failure - every rank's
/// front returns and the process exits non-zero with the reason - never a
/// process-wide unwind that skips the other ranks' cleanup.
pub(crate) fn run_rank_body(
    rank: usize,
    world: &crate::rank_group::RankWorld,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(result) => {
            if let Err(e) = &result {
                if e.downcast_ref::<crate::serve::ConfigRefusal>().is_some() {
                    world.abort_config_refusal(rank, format!("rank serve failed: {e:#}"));
                } else {
                    world.abort(rank, format!("rank serve failed: {e:#}"));
                }
            }
            result
        }
        Err(_) => {
            world.abort(rank, format!("rank {rank} thread panicked"));
            Err(anyhow::anyhow!("rank {rank} thread panicked"))
        }
    }
}

/// Run the front on its own thread.
///
/// The boot's Engram warm is installed earlier, when the row sources open, so
/// the first `/health` 200 already names the pass it is running rather than
/// the inactive default a start-after-front boot reported as `off`. This
/// function only starts the listener; it does not delay it.
pub(crate) fn start_front(
    listener: std::net::TcpListener,
    jobs: std::sync::mpsc::SyncSender<Job>,
    config: front::FrontConfig,
    epoch: std::time::Instant,
) {
    std::thread::spawn(move || {
        if let Err(error) = front::run_front(listener, jobs, config, epoch) {
            serve_err!("[  warn  ] accept front: {error}");
        }
    });
}

#[cfg(test)]
mod rank_thread_tests {
    use super::{rank_thread_name, spawn_rank};

    #[test]
    fn a_rank_thread_registers_the_name_the_host_sample_joins_on() {
        std::thread::scope(|scope| {
            let name = spawn_rank(scope, 3, || {
                std::thread::current().name().map(str::to_owned)
            })
            .expect("spawn the rank thread")
            .join()
            .expect("the rank thread");
            assert_eq!(name.as_deref(), Some("ember-rank-3"));
        });
    }

    #[test]
    fn the_rank_name_fits_the_kernel_comm_field() {
        for rank in [0usize, 3, 255] {
            assert!(rank_thread_name(rank).len() <= 15);
        }
    }
}
