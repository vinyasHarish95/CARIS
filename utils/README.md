Reusable files, one-off scripts, and ad-hoc code. Files in `utils/` are
generally not part of the core CARIS codebase; they are kept here for reuse.

`process_supervisor.py` is the production VM runtime exception: it supervises
the Flask and ACS media-gateway child processes without installing a system
service. `deploy.py` starts that supervisor and manages the VM deployment.
