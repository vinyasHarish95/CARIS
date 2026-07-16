A place to store reusable files, one-off scripts, ad-hoc code, etc.;

Files in `utils/` generally are not part of the core CARIS codebase, but stored for future reusability.

`process_supervisor.py` is the production VM runtime exception: it supervises
the Flask and ACS media-gateway child processes without installing a system
service. `deploy.py` starts that supervisor and manages the VM deployment.
