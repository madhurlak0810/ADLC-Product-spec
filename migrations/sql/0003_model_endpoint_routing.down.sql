DROP TRIGGER notify_model_routing ON base_kit;
DROP TRIGGER notify_model_routing ON model_endpoint;
DROP FUNCTION notify_model_routing();

-- The platform rows stay: before 0003 `make seed` wrote the same ones.
ALTER TABLE model_endpoint
  DROP CONSTRAINT byo_has_tenant,
  DROP COLUMN supports_json_schema,
  DROP COLUMN served_model,
  DROP COLUMN base_url,
  DROP COLUMN region,
  DROP COLUMN context_window,
  DROP COLUMN enabled;
