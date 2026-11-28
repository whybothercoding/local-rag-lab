# Administrator operations

## Accounts

`make add-user ACCOUNT=<name> ADMIN=1` creates the first administrator. Later accounts use `ADMIN=<your account>` and are employees unless `MAKE_ADMIN=1` is added.
`make totp-enroll ADMIN=<your account>` sets up the authenticator code. Until it is set up, an administrator cannot manage or review.
`make set-role`, `make set-password` and `make delete-user` change accounts. A change signs the account out.
`make recover ACCOUNT=<name> RESET_PASSWORD=1` or `RESET_TOTP=1` helps a locked-out sole administrator at the server's own terminal.

## Documents

`make sync ADMIN=<admin>` indexes the two folders. Add `FORCE=1` after a model change, or to empty the index when all documents were removed.
`make status` checks the models, the model server, keys, the index and the audit log.

## Reviewing held answers

`make reviews` signs you in and lists answers waiting for your decision. `make review` walks through one. `make approve` and `make reject` decide it with a reason.
You cannot approve your own question.
`make audit-feedback ADMIN=<admin>` shows rejected answers and the reasons given.

## Backups and retention

`make backup` writes an encrypted, checksummed snapshot that includes the documents, and `make backup-verify DIR=<folder>` checks it.
`make backup-restore DIR=<folder> OUT=<empty folder>` brings the documents back. Keep the data key somewhere else: without it a backup cannot be read.
`make retention` deletes audit records and idle conversations that are past their age limit.
`make audit-verify` checks that the audit log was not altered.
