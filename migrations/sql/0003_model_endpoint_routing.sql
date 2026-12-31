-- What the gateway needs to route from model_endpoint (adlc.model.gateway.registry): the columns
-- the baseline lacks, the platform's own endpoints, and a notification when routing data changes.

ALTER TABLE model_endpoint
  -- An operator's switch. `health` is separate: it belongs to the observability pipeline.
  ADD COLUMN enabled              boolean NOT NULL DEFAULT true,
  -- The smallest platform window, so an endpoint registered without one is not over-filled.
  ADD COLUMN context_window       int     NOT NULL DEFAULT 32768 CHECK (context_window > 0),
  ADD COLUMN region               text    NOT NULL DEFAULT 'us',
  -- NULL on hosted endpoints: the URL is per environment (SELF_HOSTED_*_URL).
  ADD COLUMN base_url             text,
  -- `model` sent to the backend. NULL: the id after "/".
  ADD COLUMN served_model         text,
  ADD COLUMN supports_json_schema boolean NOT NULL DEFAULT false,
  -- endpoint_visibility shows rows without a tenant to everyone, so a BYO row must have one.
  ADD CONSTRAINT byo_has_tenant CHECK (provider <> 'byo' OR tenant_id IS NOT NULL);

-- Platform endpoints. context_window equals the engine's --max-model-len in
-- infra/k8s/inference-*.yaml; tests/test_inference_manifests.py keeps the two in step.
--
-- PROVISIONAL (P0-02): decision record 0001 (tracker 0-04) has not been run, so these are the
-- placeholder prices the code used until now. Once it is decided, add a migration that updates
-- these rows. Prices are USD per 1M tokens.
INSERT INTO model_endpoint
  (id, tenant_id, provider, tier, price_in, price_out, context_window, supports_json_schema)
VALUES
  ('hosted/small',        NULL, 'hosted', 'small',  0.05, 0.10,  32768, true),
  ('hosted/coder-medium', NULL, 'hosted', 'medium', 0.20, 0.60,  65536, true),
  ('hosted/coder-large',  NULL, 'hosted', 'large',  0.60, 1.80, 131072, true)
-- Local databases already have these rows from an earlier `make seed`.
ON CONFLICT (id) DO UPDATE SET
  provider = EXCLUDED.provider,
  tier = EXCLUDED.tier,
  price_in = EXCLUDED.price_in,
  price_out = EXCLUDED.price_out,
  context_window = EXCLUDED.context_window,
  supports_json_schema = EXCLUDED.supports_json_schema;

-- Gateways LISTEN on this channel and drop what they cached. The payload is the tenant id, or ''
-- for a platform row, which concerns every tenant. Delivered when the transaction commits.
CREATE FUNCTION notify_model_routing() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP <> 'INSERT' THEN
    PERFORM pg_notify('adlc_model_routing', coalesce(OLD.tenant_id, ''));
  END IF;
  IF TG_OP <> 'DELETE' THEN
    PERFORM pg_notify('adlc_model_routing', coalesce(NEW.tenant_id, ''));
  END IF;
  RETURN NULL;
END $$;

CREATE TRIGGER notify_model_routing AFTER INSERT OR UPDATE OR DELETE ON model_endpoint
  FOR EACH ROW EXECUTE FUNCTION notify_model_routing();
CREATE TRIGGER notify_model_routing AFTER INSERT OR UPDATE OR DELETE ON base_kit
  FOR EACH ROW EXECUTE FUNCTION notify_model_routing();
