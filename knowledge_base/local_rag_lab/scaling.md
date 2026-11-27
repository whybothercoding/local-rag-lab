# Scaling options

Nothing here is needed on one laptop. `make setup && make models && make ui` uses one SQLite index and Ollama or the in-process extractive answerer.
Every option below is off by default, starts nothing on its own, and can be turned off again by deleting one line of `.env`.

## Vector store

Text, vectors and keywords are in one SQLite file, written in one transaction. Chunk text is stored unencrypted, so use disk encryption.

## LAN TLS

`make lan-tls` puts a Caddy reverse proxy with a local CA in front of the UI on port 8443. `make ui LAN=1` exposes the UI to the network. See LAN HTTPS in `README.md`.

## What does not scale

This is a single-author lab project. Use a TLS proxy or a private network before reaching any service from another host.
Services bind to 127.0.0.1 by default.
