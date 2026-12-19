//! Loopback socket helpers shared by the serve test subjects.
use super::*;

/// A connected loopback pair: (server side, client side).
pub(crate) fn pair() -> (NetConn, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (NetConn::new(server), client)
}

/// Close the empty client socket and wait for its FIN on the server side.
/// Dropping the client alone can race a nonblocking `peer_closed` probe.
pub(crate) fn close_client(server: &NetConn, client: TcpStream) {
    client.shutdown(std::net::Shutdown::Both).expect("shutdown");
    drop(client);
    assert_eq!(server.stream.peek(&mut [0]).expect("peer FIN"), 0);
}

pub(crate) fn read_reply(mut client: TcpStream) -> String {
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    let mut bytes = Vec::new();
    client
        .read_to_end(&mut bytes)
        .expect("complete reply through EOF");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Assert nothing is readable on the client yet: a held lane published no
/// byte. A closed peer (`Ok(0)`) is also "nothing".
pub(crate) fn assert_no_bytes(client: &mut TcpStream) {
    client.set_nonblocking(true).expect("probe without waiting");
    let mut byte = [0u8; 64];
    match client.read(&mut byte) {
        Ok(0) => {}
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
        Ok(n) => panic!(
            "a held lane published {n} byte(s): {:?}",
            String::from_utf8_lossy(&byte[..n])
        ),
        Err(error) => panic!("read: {error}"),
    }
    client
        .set_nonblocking(false)
        .expect("restore blocking mode");
}

/// Read the bytes already on the socket without waiting for close.
pub(crate) fn read_available(client: &mut TcpStream) -> String {
    client.set_nonblocking(true).expect("probe without waiting");
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match client.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("read: {error}"),
        }
    }
    client
        .set_nonblocking(false)
        .expect("restore blocking mode");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A live lane's writer may not have run yet. Read its expected bytes without
/// using a quiet socket as a publication boundary.
pub(crate) fn read_until_contains(client: &mut TcpStream, needle: &str) -> String {
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("stuck writer guard");
    let mut bytes = Vec::new();
    let mut buf = [0; 4096];
    while !bytes
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
    {
        let n = client.read(&mut buf).expect("expected publication");
        assert_ne!(n, 0, "closed before publishing {needle:?}");
        bytes.extend_from_slice(&buf[..n]);
    }
    String::from_utf8(bytes).expect("UTF-8 publication")
}
