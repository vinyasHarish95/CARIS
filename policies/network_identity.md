# Network Identity Policy

CARIS must not use client IP addresses as user identity, proxy identity,
household identity, organization identity, rate-limit keys, abuse-detection
keys, analytics dimensions, personalization inputs, authorization inputs, or
security-decision inputs.

This rule applies even when an IP address is available from the request socket,
reverse proxy headers, hosting platform metadata, logs, or future middleware.
Many legitimate users may share one public IP address, such as patients,
caregivers, and staff on a common hospital, clinic, library, residence, or
carrier network. Treating that address as a user or abuse boundary would create
false coupling between unrelated people.

Rate limiting, abuse prevention, bot mitigation, account recovery risk scoring,
and related controls are explicitly deferred while CARIS focuses on the core
product. Any future design for those controls must avoid IP-address-based
identity or throttling and must be documented before implementation.
