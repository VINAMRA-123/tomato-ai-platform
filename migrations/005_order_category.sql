-- Refund policy has category rules: some kinds of goods are never refundable.
-- Existing rows keep the default 'general' (refundable), so this changes no existing data.
alter table orders add column if not exists category text not null default 'general';
