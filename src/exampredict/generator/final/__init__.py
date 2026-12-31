"""Practice-exam generator for the final examination (additive; own registry, own configuration, own output root).

``core``     data model and registry of the task families
``exact``    exact arithmetic used while CONSTRUCTING tasks
``families`` task templates
``checks``   independent validators (never import ``exact``)
``planner``  allocation of 100 points to the topics that a resolved study scope allows
``render`` / ``build``  documents, gates and immutable publication"""
