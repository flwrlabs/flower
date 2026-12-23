:og:description: Guide to manage Flower spaces using the Deployment Runtime.
.. meta::
    :description: Guide to manage Flower spaces using the Deployment Runtime.

.. |flower_cli_space_link| replace:: ``Flower CLI``

.. _flower_cli_space_link: ref-api-cli.html#flwr-space

.. note::

    The Flower CLI uses ``space`` for what was previously called a federation.

######################
 Manage Flower Spaces
######################

A Flower space is comprised of a set of users and some or all the SuperNodes they own
that are registered with the same SuperLink. Members of a Flower space can execute runs
(e.g. to federate the training of an AI model) across all SuperNodes that are part of
it.

Spaces can be addressed by their space ID, which has the form
``@<account-name>/<space-name>``. The ``<account-name>`` is the name of the account that
created the space, and ``<space-name>`` is the name of the space.

In this how-to guide, you will:

- Learn how to see the spaces you are part of.
- Learn how to display information about a specific space.

.. note::

    This guide covers inspecting spaces through the Flower CLI when using a self-hosted
    SuperLink. To create and manage spaces in the SuperGrid dashboard, see
    :doc:`how-to-create-and-manage-spaces`.

*************
 List Spaces
*************

With the |flower_cli_space_link|_, you can easily inspect the spaces your Flower account
is part of:

.. code-block:: shell

    $ flwr space list

The above command will display a table with a row for each space you are part of. In
this case there is one space: ``@none/default``. Its space name is ``default``, and it
belongs to the ``none`` account:

.. code-block:: shell

    📄 Listing spaces...
    ┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┓
    ┃     Space     ┃                    Description                     ┃  Runtime   ┃ Status ┃
    ┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━┩
    │ @none/default │ A space for testing and development purposes.      │ deployment │ active │
    └───────────────┴────────────────────────────────────────────────────┴────────────┴────────┘

*****************
 Inspect a Space
*****************

Use ``flwr space list --space <space-id>`` to see the following information about a
space:

- The members of the space.
- The SuperNodes registered with the space and their status.
- The runs executed via the space.

.. code-block:: shell

    $ flwr space list local-deployment --space="@none/default"

Then, assuming that there are two ``SuperNodes`` connected and that three runs have been
submitted through the space, a representative output would be similar to:

.. code-block:: shell

    📄 Showing space '@none/default'...
        Space Members
    ┏━━━━━━━━━━━━━━┳━━━━━━━━┓
    ┃ Account Name ┃  Role  ┃
    ┡━━━━━━━━━━━━━━╇━━━━━━━━┩
    │ none         │ Member │
    └──────────────┴────────┘
           SuperNodes in the Space
    ┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┓
    ┃       Node ID        ┃ Owner ┃ Status ┃
    ┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━┩
    │ 1277309880252492806  │ none  │ online │
    ├──────────────────────┼───────┼────────┤
    │ 13280365719060659445 │ none  │ online │
    └──────────────────────┴───────┴────────┘
                                Runs in the Space
    ┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
    ┃       Run ID        ┃             App            ┃       Status       ┃ Elapsed  ┃
    ┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
    │ 6665860355925098787 │ @flwrlabs/vision==1.0.0    │ finished:completed │ 00:00:24 │
    ├─────────────────────┼────────────────────────────┼────────────────────┼──────────┤
    │ 6896250833792831197 │ @flwrlabs/analytics==2.0.0 │ finished:stopped   │ 00:00:08 │
    ├─────────────────────┼────────────────────────────┼────────────────────┼──────────┤
    │ 3918106370412458251 │ @flwrlabs/llm==1.5.0       │ running            │ 00:00:02 │
    └─────────────────────┴────────────────────────────┴────────────────────┴──────────┘

Note how the ``SuperNodes`` table shows a subset of the information available via the
command ``flwr supernode list`` (Learn more about this command in the
:doc:`how-to-authenticate-supernodes` guide). Similarly, the ``Runs`` table shows a
subset of the information available via the ``flwr list`` command.
