:og:description: Create and manage Flower spaces in SuperGrid.
.. meta::
    :description: Create and manage Flower spaces in SuperGrid.

#######################################
 Create and Manage Spaces on SuperGrid
#######################################

This guide shows how to create and manage spaces in SuperGrid. A space is a workspace
for a group of users and the SuperNodes that can take part in Flower runs.

.. note::

    This guide assumes you already have a Flower account on `flower.ai
    <https://flower.ai/>`__ and can access SuperGrid.

SuperGrid supports two space types:

- **Simulation spaces** run Flower Apps with simulated SuperNodes. Use this when you
  want to test or iterate on an app before connecting real SuperNodes.
- **Deployment spaces** run Flower Apps on connected SuperNodes.

.. note::

    Deployment spaces require deployment access. Contact hello@flower.ai to request it.

All space members can see runs launched by other members. They can also launch new runs
in the space.

The sections below show the SuperGrid UI workflow. At the end of this page, the same
steps are shown in compact form with the Flower CLI.

****************
 Create a Space
****************

Open SuperGrid and go to `the Spaces page <https://flower.ai/federations/>`__. Choose
whether you want to create a simulation space or a deployment space, then provide the
space name and the required configuration.

Use 1 to 40 characters for the space name. You can use lowercase ASCII letters,
digits (``0-9``), hyphens (``-``), underscores (``_``), and plus signs (``+``).

.. note::

    There is no limit on the number of spaces you can create.

To create a simulation space, click ``New Space``, select ``Simulation``, choose a space
name, set the number of simulated SuperNodes, and click ``Create``. You can change the
number of simulated SuperNodes later if needed. To begin with, start with a small number
of SuperNodes, such as 5 or 10, to keep runs fast.

For a deployment space, choose ``Deployment`` instead of ``Simulation`` when creating
the space. Choose a meaningful name and click ``Create``.

In the spaces dashboard, you can identify the type of each space by the label next to
its name. The screenshot below shows two spaces, one for simulation and one for
deployment.

.. image:: ./_static/federation_list_management.png
    :alt: Space list showing the newly created spaces
    :align: center
    :target: ./_static/federation_list_management.png

For deployment spaces, you also need to add SuperNodes to the space. You can add your
own SuperNodes now by following the :doc:`guide on how to connect SuperNodes to
SuperGrid <how-to-connect-supernodes-to-supergrid>`, or you can do it later. SuperGrid
spaces become most useful when several members collaborate on runs, each with their own
SuperNodes. The next section shows how to invite other users to join.

****************
 Manage a Space
****************

The membership instructions below apply to spaces created under your own account.
Organization-owned spaces inherit membership from the organization, so you add or
remove members at the organization level.

After creating a space, the owner can invite other Flower users to collaborate. Invited
users become space members after accepting the invitation. Members can connect their own
SuperNodes, inspect runs launched in the space, and submit their own runs.

Space ownership controls administrative actions:

- The owner can invite users.
- The owner can remove users from the space.
- The owner can archive the space when the collaboration is complete.
- Members can leave the space themselves.

Invite Users
============

Invite users when you want multiple people to collaborate in the same space, inspect
runs, launch new runs, and contribute their own SuperNodes. You can invite users to both
simulation and deployment spaces, but only deployment spaces can have real SuperNodes
connected to them.

Open your space and navigate to the ``Members`` tab. If this is a new space, you will
see only your own account listed as the owner.

.. image:: ./_static/invite_members_view.png
    :alt: Members tab showing the space owner
    :align: center
    :target: ./_static/invite_members_view.png

Click ``Invite User``, enter the username of the Flower account you want to invite, and
click ``Send Invitation``.

.. image:: ./_static/invite_create_window.png
    :alt: Invite user dialog in SuperGrid
    :align: center
    :target: ./_static/invite_create_window.png

The invitation appears in the member list with status ``Pending`` until the invited user
accepts it. While it is pending, the owner can revoke the invitation by clicking the
delete icon.

.. image:: ./_static/invite_pending.png
    :alt: Pending invitation in the space members list
    :align: center
    :target: ./_static/invite_pending.png

The invited user will see the invitation when they sign in to `flower.ai
<https://flower.ai/>`__ and open their profile page. The invitation shows the space ID
and the username of the user who sent it.

.. image:: ./_static/invitee_invite_view.png
    :alt: Pending space invitation on the invited user's profile page
    :align: center
    :target: ./_static/invitee_invite_view.png

After accepting the invitation, the user becomes a member of the space. From that point
on, the user can see the space in their dashboard, inspect runs, launch new runs, and,
for deployment spaces, connect their own SuperNodes. Members can leave the space at any
time.

.. image:: ./_static/invite_accepted.png
    :alt: Space members list showing an accepted invitation
    :align: center
    :target: ./_static/invite_accepted.png

Archive a Space
===============

Archive a space when a project or collaboration has ended. Only the space owner can
archive it.

To archive a space, click the archive icon shown in the spaces dashboard. After
confirming, the space is archived and moved to the archived spaces list. The screenshot
below shows the space after it has been archived.

.. image:: ./_static/archived_federation_view.png
    :alt: Archived space view in SuperGrid
    :align: center
    :target: ./_static/archived_federation_view.png

Before archiving a space, make sure the collaboration is complete and members no longer
need to launch workloads in it. Once archived, the space is kept as a historical record
instead of an active workspace. New runs cannot be launched, and users or SuperNodes can
no longer be added or removed.

**********
 Advanced
**********

Everything shown above in the SuperGrid UI can also be done with the :doc:`Flower CLI
<ref-api-cli>`.

Log in to SuperGrid:

.. code-block:: shell

    $ flwr login supergrid

Create spaces:

.. code-block:: shell

    # Create a deployment space
    $ flwr space create <space-name> supergrid \
        --description "<space-description>"

    # Create a simulation space
    $ flwr space create <space-name> supergrid \
        --description "<space-description>" \
        --simulation

With a space name alone, the SuperLink uses your personal namespace. To select a
namespace explicitly, use ``flwr space create @<namespace>/<space-name> supergrid``.

List spaces and show space details:

.. code-block:: shell

    # List all spaces you are a member of
    $ flwr space list supergrid
    # Show details of a space (i.e. members, SuperNodes, runs)
    $ flwr space list supergrid --space @<username>/<space-name>

Configure a simulation space. For example, change the number of simulated SuperNodes:

.. code-block:: shell

    $ flwr space simulation-config @<username>/<space-name> supergrid \
        --num-supernodes 20

.. note::

    For more Simulation Runtime options, see the ``Customize the Simulation Runtime``
    section in the :doc:`Simulation Runtime documentation <how-to-run-simulations>`.

Manage space invitations:

.. code-block:: shell

    # Create an invitation for a user to join a space
    $ flwr space invite create <account-name> \
        @<username>/<space-name> supergrid
    # List invitations for your account (created and received)
    $ flwr space invite list supergrid
    # Accept an invitation to join a space
    $ flwr space invite accept @<username>/<space-name> supergrid
    # Revoke an invitation you created
    $ flwr space invite revoke <account-name> \
        @<username>/<space-name> supergrid

Remove an account from a space. This can only be done by the space owner.

.. code-block:: shell

    $ flwr space remove-account @<username>/<space-name> \
        <account-name> supergrid

Only the space owner can archive a space. Archiving is permanent.

.. code-block:: shell

    $ flwr space archive @<username>/<space-name> supergrid
