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

For example, put the following in a SuperNode-owned ``/etc/flower/site.toml``. The first
entry uses a directory already mounted read-only inside the ClientApp. A mount is
appropriate when the App is allowed to read it throughout its lifetime. The operator
must enforce that boundary at the filesystem level.

.. code-block:: toml

    [datasets.prepared]
    source = "/inputs/prepared"

    [dataset-mappings."@none/default"]
    training-data = "prepared"

Each call reads the current mapping. The Runtime takes the federation and the App bundle
hash from its own run record. By default the mapping applies to ClientApps in the
federation. To restrict a dataset to specific reviewed bundles, add ``fab-hashes =
["<full FAB hash>"]`` under its dataset entry. Keep the mapping and data stable during a
run.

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

On a node with this option, ClientApps can launch only dataset connector tasks. The
SuperNode appends each dataset authorization decision to
``/etc/flower/site.audit.jsonl`` next to the policy. Pre-create the audit file with
write access for the SuperNode and keep the policy read-only. A failed audit write
blocks access. The record identifies the site, federation, run, bundle, requesting task,
connector task, input and approved dataset. It records permission to open the input. Use
storage logs for actual reads and forward the decision log to protected storage for
retention.

****************
 Read the input
****************

In the ClientApp handler, pass a function that takes a directory and builds the
application's loader. Keep the training loop inside the block.

.. code-block:: python

    from flwr.clientapp import open_dataset

    with open_dataset(
        "training-data",
        context=context,
        reader=training_loader,
    ) as loader:
        for features, targets in loader:
            train_step(features, targets)

For preprocessing, map a separate input and use ``reader=Path`` from ``pathlib`` to get
the directory. Finish reading before leaving the block. Preprocessing writes and
validates its output separately. Register the new output under a fresh dataset ID, then
explicitly map it to the intended input.

**************************
 Connect a remote service
**************************

A site can use a different HTTPS service for each dataset or share a service across
several entries. For example, replace the local dataset entry above with the following
and keep the same federation mapping.

.. code-block:: toml

    [datasets.prepared]
    service = "https://data.example.org/open"
    token-file = "prepared.token"
    download-host = "example-bucket.s3.eu-west-1.amazonaws.com"

Give each service token access only to its intended dataset. The connector sends a
bearer-authenticated POST to the configured URL with ``{"dataset_id": "prepared",
"expires_in": 300}``. The service returns a Unix expiry in seconds and a map of relative
filenames to signed HTTPS GET URLs in an uncompressed JSON response (up to 1 MiB). Log
the issuance outcome and the incoming ``X-Request-ID`` header to correlate it with the
SuperNode's ``connector_task_id``. Keep bearer tokens and signed URLs out of logs. The
service must enforce expiry and restrict the object list. Issued URLs can be reused
until they expire, including after a policy change.

Here is a minimal S3 service using FastAPI and boto3. Run it behind HTTPS with a
read-only storage identity. The service chooses the bucket, keys and lifetime. Use a
random service token in ``prepared.token`` and provision it to the service as
``SITE_DATA_TOKEN``.

.. code-block:: python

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
    def open_data(request: dict, authorization: str = Header()):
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
        return {"expires_at": expires_at, "files": files}

The ClientApp downloads each file directly from the configured host before calling the
reader. Allow enough disk space for the whole dataset. Each transfer must start before
the grant expires. The temporary directory is removed when the block exits, including on
reader errors.
