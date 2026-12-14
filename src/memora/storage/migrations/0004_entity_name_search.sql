-- FTS index for entity aliases/names. rowid maps to entity_names.rowid.
CREATE VIRTUAL TABLE entity_names_fts USING fts5(
  name, entity_id UNINDEXED, episode_id UNINDEXED, namespace UNINDEXED,
  tokenize = 'unicode61 remove_diacritics 2'
);

INSERT INTO entity_names_fts (rowid, name, entity_id, episode_id, namespace)
SELECT n.rowid, n.name, n.entity_id, n.episode_id, e.namespace
FROM entity_names n
JOIN entities e ON e.id = n.entity_id;

CREATE TRIGGER entity_names_fts_insert
AFTER INSERT ON entity_names
BEGIN
  INSERT INTO entity_names_fts (rowid, name, entity_id, episode_id, namespace)
  SELECT NEW.rowid, NEW.name, NEW.entity_id, NEW.episode_id, e.namespace
  FROM entities e
  WHERE e.id = NEW.entity_id;
END;

CREATE TRIGGER entity_names_fts_delete
AFTER DELETE ON entity_names
BEGIN
  INSERT INTO entity_names_fts (
    entity_names_fts, rowid, name, entity_id, episode_id, namespace
  )
  SELECT 'delete', OLD.rowid, OLD.name, OLD.entity_id, OLD.episode_id, e.namespace
  FROM entities e
  WHERE e.id = OLD.entity_id;
END;
