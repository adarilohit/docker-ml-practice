CREATE TABLE athletes (
    id      SERIAL PRIMARY KEY,
    name    VARCHAR(100),
    speed   NUMERIC,
    score   INTEGER
);

INSERT INTO athletes (name, speed, score) VALUES
    ('Alice', 9.8,  88),
    ('Bob',   10.2, 72),
    ('Carol', 9.5,  95),
    ('Dave',  11.1, 61),
    ('Eve',   9.9,  84);