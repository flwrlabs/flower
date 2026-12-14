#################################
 Connect site datasets to an App
#################################

A ClientApp can use the same input name at every site. Each SuperNode operator maps that
name to a local dataset for the run's federation. The Runtime authorizes the request. A
separate ``flwr-connector`` task obtains access and the ClientApp reads the files
directly.

********************
 Configure the site
********************

Keep the policy, service tokens, executor secret and audit directory private to their
owning services. Isolate ClientApps from these files, other tasks and their processes.
Use separate workload identities and filesystem permissions. The local subprocess
executor runs tasks as the same OS user. Use it for trusted Apps only. For untrusted
Apps, isolate each task and keep the connector's executable and environment under
operator control.

Put the following in a SuperNode-owned ``/etc/flower/site.toml``. For sites that need
enforceable access control and a record of reads, use an HTTPS service. The
:ref:`site-service-example` below shows one implementation.

.. code-block:: toml

    [datasets.prepared]
    service = "https://data.example.org/open"
    token-file = "prepared.token"
    download-host = "example-bucket.s3.eu-west-1.amazonaws.com"

    [dataset-mappings."@none/default"]
    training-data = "prepared"

Flower registers one dataset connector per federation and binds it to each eligible
training run. It stores no site secrets in that binding. Each open checks the active
ClientApp, confirms run status and membership with the SuperLink over Fleet and reads
the current mapping. If Fleet is unavailable the request fails. You can rotate the file
or its symlink between opens. Relative token paths and the audit log are next to the
configured path.

By default the mapping applies to ClientApps in the federation. To restrict access to
reviewed bundles, set ``fab-hashes = ["<full FAB hash>"]`` under the dataset entry.
Removing a mapping prevents new grants. Files already copied into the App and links
already issued remain usable until removed or expired.

For a trusted pilot, replace the dataset entry with a read-only directory already
mounted in the App. The App can read that mount throughout its lifetime, including
outside ``open_dataset``. A mapping cannot enforce file permissions or observe those
reads.

.. code-block:: toml

    [datasets.prepared]
    source = "/inputs/prepared"

Start the SuperNode and its external SuperExec with TLS and the same private SuperExec
authentication secret. Follow :doc:`how-to-enable-tls-connections` and
:doc:`how-to-authenticate-supernodes` to establish the site identity. The example uses
local hostnames covered by the certificates.

.. code-block:: bash

    flower-supernode --superlink localhost:9092 --root-certificates ca.crt \
        --host 127.0.0.1 --port 9094 --isolation process \
        --ssl-certfile server.crt --ssl-keyfile server.key --ssl-ca-certfile ca.crt \
        --superexec-auth-secret-file executor.secret --dataset-config /etc/flower/site.toml

    # In the executor environment
    flower-superexec --runtime-api-address 127.0.0.1:9094 --root-certificates ca.crt \
        --superexec-auth-secret-file executor.secret

On an opted-in node ClientApps may launch only the dataset connector. Allow capacity for
the ClientApp and its connector to run concurrently. The connector stops polling for its
first request after 60 seconds. An in-flight HTTP call can take longer. The SuperNode
stops dependent connector tasks when the ClientApp finishes or loses its heartbeat.

Trace a request through the following records. Forward logs to protected storage and
omit signed query strings and bearer tokens.

- The SuperNode writes ``dataset.authorization`` to ``/etc/flower/site.audit.jsonl``.
  Pre-create this file with write access for the SuperNode and keep the policy
  read-only. A failed audit write blocks access. The result is ``denied`` or
  ``policy_matched``. A match can still be followed by a sync or issuance failure
- The service logs ``dataset.issuance`` when it creates the signed URLs. Match
  ``X-Request-ID`` to the SuperNode's ``connector_task_id``
- Storage access logs record actual GETs and their status. The standard ClientApp
  downloader sends ``User-Agent: flwr-dataset/<request ID>`` for correlation. Clients
  can change this value, so use the storage provider's own audit records as evidence of
  access

****************
 Read the input
****************

In the ClientApp handler, open the named directory and build the loader inside the
block. The Runtime supplies the authenticated task identity.

.. code-block:: python

    from flwr.clientapp import open_dataset

    with open_dataset("training-data") as path:
        for features, targets in training_loader(path):
            train_step(features, targets)

For preprocessing, map a separate input and finish reading it inside the block. Write
and validate the output separately. Register the new output under a fresh dataset ID,
then explicitly map it to the training input.

.. code-block:: python

    with open_dataset("raw-data") as path:
        run_preprocessing(path, output_dir)

.. _site-service-example:

**************************
 Connect a remote service
**************************

A site can run one HTTPS service per dataset or share a service across several entries.

Give each service token access only to its intended dataset. The connector sends a
bearer-authenticated POST to the configured URL with ``{"dataset_id": "prepared",
"expires_in": 300}``. The service returns a Unix expiry in seconds and a map of relative
filenames to signed HTTPS GET URLs in an uncompressed JSON response (up to 1 MiB). Log
the issuance outcome and the incoming ``X-Request-ID`` header to correlate it with the
SuperNode's ``connector_task_id``. Keep bearer tokens and signed URLs out of logs. The
service must enforce expiry and restrict the object list. Issued URLs can be reused
until they expire, including after a policy change.

Here is a minimal S3 service using FastAPI and boto3. Run it behind HTTPS with a
read-only storage identity. The service chooses the bucket, keys and lifetime. Enable
INFO logging for the ``site`` logger to record issuance. Use a random service token in
``prepared.token`` and provision it to the service as ``SITE_DATA_TOKEN``.

.. code-block:: python

    import logging
    import os
    import secrets
    import time

    import boto3
    from botocore.config import Config
    from fastapi import FastAPI, Header, HTTPException

    app = FastAPI()
    token = os.environ["SITE_DATA_TOKEN"]
    if not token:
        raise ValueError("Missing site data token")
    s3 = boto3.Session().client(
        "s3",
        region_name="eu-west-1",
        endpoint_url="https://s3.eu-west-1.amazonaws.com",
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )


    @app.post("/open")
    def open_data(
        request: dict, x_request_id: int = Header(), authorization: str = Header()
    ):
        if not secrets.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(403)
        if request != {"dataset_id": "prepared", "expires_in": 300}:
            raise HTTPException(403)
        expires_at = int(time.time()) + 300
        files = {}
        for name in ("features.csv", "labels.csv"):
            files[name] = s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": "example-bucket", "Key": f"prepared/{name}"},
                ExpiresIn=300,
            )
        logging.getLogger("site").info(
            "dataset.issuance dataset=prepared request_id=%d", x_request_id
        )
        return {"expires_at": expires_at, "files": files}

The ClientApp downloads each file directly from storage before yielding the directory.
Allow enough disk space for the whole dataset. Each transfer must start before the grant
expires. The temporary directory is removed when the block exits, including on reader
errors.
