-- Run once as an admin. This role, not the prompt, is the boundary.
CREATE ROLE analyst_ro LOGIN;          -- set the password with \password
REVOKE CREATE ON SCHEMA public FROM PUBLIC;   -- default since PG 15
GRANT USAGE ON SCHEMA public TO analyst_ro;
GRANT SELECT ON orders, order_items, customers, products TO analyst_ro;
ALTER ROLE analyst_ro SET default_transaction_read_only = on;
ALTER ROLE analyst_ro SET statement_timeout = '5s';
ALTER ROLE analyst_ro CONNECTION LIMIT 10;
