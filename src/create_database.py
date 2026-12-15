from db import get_connection

DB_NAME = "poster_db"

conn = get_connection(dbname="postgres")
conn.autocommit = True
cur = conn.cursor()

cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,))
if cur.fetchone():
    print(f"'{DB_NAME}' zaten var.")
else:
    cur.execute(f'CREATE DATABASE "{DB_NAME}"')
    print(f"'{DB_NAME}' oluşturuldu.")

cur.close()
conn.close()