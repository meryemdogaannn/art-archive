from db import PROJECT_ROOT, get_connection

sql = (PROJECT_ROOT / "db" / "schema.sql").read_text(encoding="utf-8")

conn = get_connection()
cur = conn.cursor()
cur.execute(sql)
conn.commit()

cur.execute("""
    SELECT table_name FROM information_schema.tables
    WHERE table_schema = 'public' ORDER BY table_name
""")
print("Oluşturulan tablolar:")
for row in cur.fetchall():
    print(" -", row[0])

cur.close()
conn.close()