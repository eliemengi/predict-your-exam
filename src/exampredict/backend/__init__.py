"""Module-independent backend interfaces (course registry, materials, scopes, runs, artifacts).

Nothing in here may assume a subject: no topic names, unit numbers, examiners or file names of a course. A course
plugs in through ``config/courses/<course_id>.yaml`` and an adapter that implements ``contracts.CourseAdapter``
(boundary test: ``tests/unit/test_backend.py``). All stores are append-only files; migration 0005
holds the matching PostgreSQL tables."""
