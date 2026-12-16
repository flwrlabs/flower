######################
 Flower CLI reference
######################

****************
 Basic Commands
****************

.. _flwr-apiref:

``flwr`` CLI
============

.. click:: flwr.cli.app:typer_click_object
    :prog: flwr
    :nested: full

.. _flower-superlink-apiref:

``flower-superlink``
====================

.. argparse::
    :module: flwr.superlink.cli.flower_superlink
    :func: _parse_args_run_superlink
    :prog: flower-superlink

Set ``FLWR_SUPERLINK_HTTP_KEEP_ALIVE_TIMEOUT`` to configure how long SuperLink keeps an
idle HTTP connection open between requests. The value is a non-negative integer in
seconds and defaults to ``5``.

.. _flower-supernode-apiref:

``flower-supernode``
====================

.. argparse::
    :module: flwr.supernode.cli.flower_supernode
    :func: _parse_args_run_supernode
    :prog: flower-supernode

*******************
 Advanced Commands
*******************

.. _flower-superexec-apiref:

``flower-superexec``
====================

.. argparse::
    :module: flwr.supercore.cli.flower_superexec
    :func: _parse_args
    :prog: flower-superexec
