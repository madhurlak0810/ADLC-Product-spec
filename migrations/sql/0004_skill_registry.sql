-- What the skill registry needs to serve published versions from Postgres
-- (adlc.control.skill_registry.registry). Publishing a version twice is already impossible:
-- skill has UNIQUE (owner, name) and skill_version has PRIMARY KEY (skill_id, semver).

-- 0001 made versions immutable with rules that silently ignore UPDATE and DELETE. A trigger
-- says so instead, and unlike a rule it allows INSERT ... ON CONFLICT.
DROP RULE skill_version_no_update ON skill_version;
DROP RULE skill_version_no_delete ON skill_version;

ALTER TABLE skill_version
  ADD COLUMN digest      text,                      -- hex sha256 of the package tarball
  ADD COLUMN description text NOT NULL DEFAULT '';  -- what skill selection shows the model

-- Rows from an earlier `make seed`, the only writer so far, and only of adlc-spec. The
-- placeholder signature is "sha256:<digest>".
UPDATE skill_version SET digest = substr(signature, length('sha256:') + 1);
UPDATE skill_version v
  SET description = 'Turn an approved requirement into a spec with testable acceptance criteria.'
  FROM skill k
  WHERE k.id = v.skill_id AND k.owner = 'platform' AND k.name = 'adlc-spec';

ALTER TABLE skill_version
  ALTER COLUMN digest SET NOT NULL,
  ALTER COLUMN description DROP DEFAULT,
  ADD CONSTRAINT digest_is_sha256 CHECK (digest ~ '^[0-9a-f]{64}$');

CREATE FUNCTION refuse_skill_version_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'skill_version is immutable: % refused', TG_OP
    USING ERRCODE = 'restrict_violation';
END $$;

CREATE TRIGGER immutable BEFORE UPDATE OR DELETE ON skill_version
  FOR EACH ROW EXECUTE FUNCTION refuse_skill_version_change();
