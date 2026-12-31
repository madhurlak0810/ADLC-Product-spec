DROP TRIGGER immutable ON skill_version;
DROP FUNCTION refuse_skill_version_change();

ALTER TABLE skill_version
  DROP CONSTRAINT digest_is_sha256,
  DROP COLUMN description,
  DROP COLUMN digest;

CREATE RULE skill_version_no_update AS ON UPDATE TO skill_version DO INSTEAD NOTHING;
CREATE RULE skill_version_no_delete AS ON DELETE TO skill_version DO INSTEAD NOTHING;
