# Security policy

The latest public beta is the maintained release. Archived research code is supplied for study.

## Report a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/huzaifa07mcs/Folio-AI-Detector/security/advisories/new). Include the release, operating system, impact and minimal steps using synthetic input. Avoid posting exploit details, private documents or secrets in an issue. If private reporting is unavailable, request a private contact from the maintainer without technical details.

## Running Folio

Keep the service on the loopback address. It has no user accounts or remote access controls. Only open documents you trust. Extraction runs in a separate process with input limits and a timeout. The process still has your account's permissions.

The bundled classifier checks the coefficient file against the repository digest. Download code and weights together from a trusted release. A digest stored alongside a file cannot authenticate an untrusted distribution. Session feedback is counted in memory. Folio does not intentionally store submitted writing.
