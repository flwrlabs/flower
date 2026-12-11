############################
 Flower Model Documentation
############################

Welcome to Flower Model documentation. `Flower <https://flower.ai>`_ builds tools and
models for collaborative AI.

***************************
 Join the Flower Community
***************************

The Flower Community includes researchers, engineers, students, professionals,
academics, and other people building collaborative AI systems.

.. grid:: auto
    :gutter: 2
    :class-container: community-buttons

    .. grid-item::

        .. button-link:: https://flower.ai/join-slack
            :color: primary
            :shadow:

            Join us on Slack

    .. grid-item::

        .. button-link:: https://discuss.flower.ai
            :color: primary
            :shadow:

            Join us on Flower Discuss

***************
 Flower Models
***************

Flower models include open-weight releases and models available through Flower-managed
or supported private deployments. These pages describe model capabilities, release
formats, deployment options, evaluation results, safety information, and limitations.

With Flower Model documentation, you can:

- Learn the intended uses and limitations of Flower Labs model releases.
- Choose between full-precision and quantized model artifacts, where available.
- Run supported models locally, through Python libraries and serving runtimes, or
  through Flower-managed and private deployments.
- Review architecture, evaluation, and safety information.

Endeavor is a frontier-class generalist model. The latest release, Endeavor
|endeavor_version|, supports a :ref:`context window of up to 1M tokens
<endeavor-context-limits>`. Endeavor 1.0 remains available. See :ref:`Available versions
<endeavor-versions>`.

The first documented model is Lizzy 7B, a UK-oriented assistant model available as both
a BF16 Safetensors checkpoint and GGUF quantizations.

For product details, see the `Endeavor model page <https://flower.ai/models/endeavor/>`_
and the `Lizzy model page <https://flower.ai/models/lizzy/>`_. For background on Flower
Labs research, see `Flower Research <https://flower.ai/research/>`_.

Model guides
============

Model guides provide practical information about Flower Labs models.

.. toctree::
    :maxdepth: 1
    :caption: Models

    endeavor
    lizzy-7b

How-to guides
=============

How-to guides provide step-by-step instructions to help you accomplish specific tasks.

.. toctree::
    :maxdepth: 1
    :caption: How-to Guides

    enterprise
    how-to-run-lizzy

Explanations
============

Explanations provide background on model evaluation, release formats, and deployment
trade-offs.

.. toctree::
    :maxdepth: 1
    :caption: Explanations

    lizzy-training-and-evaluation
    lizzy-gguf
    troubleshooting
