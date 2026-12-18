//! Download resume + checksum checks against a tiny local HTTP server.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agent_core::setup::{download, sha256_file};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Serves `body`, honouring `Range: bytes=N-`. Returns the base URL and a
/// counter of requests that asked for a range.
async fn serve(body: Vec<u8>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let ranged = Arc::new(AtomicUsize::new(0));
    let r = ranged.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let body = body.clone();
            let r = r.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let start = req
                    .lines()
                    .find_map(|l| l.strip_prefix("range: bytes="))
                    .and_then(|v| v.trim().trim_end_matches('-').parse::<usize>().ok());
                let (status, slice) = match start {
                    Some(s) => {
                        r.fetch_add(1, Ordering::SeqCst);
                        ("206 Partial Content", &body[s..])
                    }
                    None => ("200 OK", &body[..]),
                };
                let head = format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", slice.len());
                sock.write_all(head.as_bytes()).await.unwrap();
                sock.write_all(slice).await.unwrap();
            });
        }
    });
    (url, ranged)
}

fn sha(data: &[u8]) -> String {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("x");
    std::fs::write(&p, data).unwrap();
    sha256_file(&p).unwrap()
}

#[tokio::test]
async fn downloads_and_verifies() {
    let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let (url, _) = serve(body.clone()).await;
    let d = tempfile::tempdir().unwrap();
    let dest = d.path().join("m.gguf");
    let calls = AtomicUsize::new(0);
    download(&format!("{url}/m.gguf"), &dest, &sha(&body), body.len() as u64, &|_, _| {
        calls.fetch_add(1, Ordering::SeqCst);
    })
    .await
    .unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), body);
    assert!(calls.load(Ordering::SeqCst) >= 1);
    assert!(!d.path().join("m.gguf.part").exists());
}

#[tokio::test]
async fn resumes_a_partial_download() {
    let body: Vec<u8> = (0..200_000u32).map(|i| (i % 199) as u8).collect();
    let (url, ranged) = serve(body.clone()).await;
    let d = tempfile::tempdir().unwrap();
    let dest = d.path().join("m.gguf");
    std::fs::write(d.path().join("m.gguf.part"), &body[..123_456]).unwrap();
    download(&format!("{url}/m.gguf"), &dest, &sha(&body), body.len() as u64, &|_, _| {}).await.unwrap();
    assert_eq!(ranged.load(Ordering::SeqCst), 1, "should have asked for the rest only");
    assert_eq!(std::fs::read(&dest).unwrap(), body);
}

#[tokio::test]
async fn bad_checksum_is_rejected_and_cleaned_up() {
    let body = b"hello world".to_vec();
    let (url, _) = serve(body.clone()).await;
    let d = tempfile::tempdir().unwrap();
    let dest = d.path().join("m.gguf");
    let err =
        download(&format!("{url}/m.gguf"), &dest, &"0".repeat(64), body.len() as u64, &|_, _| {}).await.unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"));
    assert!(!dest.exists() && !d.path().join("m.gguf.part").exists());
}

#[tokio::test]
async fn wrong_size_is_rejected() {
    let body = b"short".to_vec();
    let (url, _) = serve(body.clone()).await;
    let d = tempfile::tempdir().unwrap();
    let err =
        download(&format!("{url}/m.gguf"), &d.path().join("m.gguf"), &sha(&body), 999, &|_, _| {}).await.unwrap_err();
    assert!(err.to_string().contains("incomplete"), "{err}");
}
