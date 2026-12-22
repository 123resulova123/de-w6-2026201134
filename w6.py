# w6.py — PySpark, skew və data lake.  İşə salma: python w6.py <addım 1..6>
import os, sys, time, glob
os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
from pyspark.sql import SparkSession, functions as F

SID = "2026201134"
STEP = int(sys.argv[1])
os.makedirs("results", exist_ok=True)

class Tee:  # ekrana və results/stepN.txt faylına eyni anda yazır
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()

sys.stdout = Tee(f"results/step{STEP}.txt")

spark = (SparkSession.builder.master("local[*]").appName(f"w5_{SID}")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.adaptive.enabled", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

def timed(label, fn):
    spark.sparkContext.setJobDescription(label)
    t = time.perf_counter(); r = fn()
    print(f"[VAXT] {label}: {time.perf_counter() - t:.2f} s")
    return r

def run(df):  # bütün sətirləri hesablayır, heç nə saxlamır
    df.write.format("noop").mode("overwrite").save()

raw = spark.read.parquet(f"trips_{SID}")
zones = spark.read.csv(f"zones_{SID}.csv", header=True, inferSchema=True)

clean = (raw.withColumn("payment", F.lower(F.trim("payment")))
            .filter((F.col("fare") > 0) & (F.col("distance_km") > 0))
            .withColumn("day", F.to_date("pickup_ts")))

def joined(broadcast=True):
    z = F.broadcast(zones) if broadcast else zones
    return clean.join(z, clean.pickup_zone == z.zone_id, "left")

def agg(df):
    return df.groupBy("district", "day").agg(
        F.count("*").alias("trips"),
        F.round(F.sum("fare"), 2).alias("revenue"),
        F.round(F.avg("distance_km"), 3).alias("avg_km"))

print("CPU nüvə:", os.cpu_count(), "| Spark:", spark.version)

if STEP == 1:
    print("Sətir sayı:", raw.count())
    print("Partition sayı:", raw.rdd.getNumPartitions())
    raw.printSchema()

elif STEP == 2:
    total = raw.count()
    print("Cəmi:", total)
    raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]).show()
    print("Mənfi fare:", raw.filter("fare < 0").count())
    print("Sıfır fare:", raw.filter("fare = 0").count())
    print("distance_km <= 0:", raw.filter("distance_km <= 0").count())
    print("Təkrar trip_id:", total - raw.select("trip_id").distinct().count())
    print("Ödəniş (əvvəl):")
    raw.groupBy(F.concat(F.lit("'"), F.col("payment"), F.lit("'")).alias("payment")).count().show()
    print("Ödəniş (sonra):")
    clean.groupBy("payment").count().show()
    print("Təmizləmədən sonra:", clean.count())

elif STEP == 3:
    res = agg(joined(True))
    res.explain("formatted")
    timed("broadcast join", lambda: run(res))
    res.orderBy("district", "day").show(10)

    clean.createOrReplaceTempView("trips")
    zones.createOrReplaceTempView("zones")
    sql = spark.sql("""
        SELECT /*+ BROADCAST(z) */ z.district, t.day, COUNT(*) AS trips,
               ROUND(SUM(t.fare), 2) AS revenue, ROUND(AVG(t.distance_km), 3) AS avg_km
        FROM trips t LEFT JOIN zones z ON t.pickup_zone = z.zone_id
        GROUP BY z.district, t.day""")
    diff = (res.join(sql.selectExpr("district", "day", "trips t2", "revenue r2"), ["district", "day"], "full")
               .filter("trips IS NULL OR t2 IS NULL OR trips <> t2 OR abs(revenue - r2) > 0.02").count())
    print("DataFrame və SQL fərqli sətir:", diff)

    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    res2 = agg(joined(False))
    res2.explain("formatted")
    timed("broadcast-sız join", lambda: run(res2))

elif STEP == 4:
    total = clean.count()
    top = clean.groupBy("pickup_zone").count().orderBy(F.desc("count"))
    top.withColumn("pay_%", F.round(F.col("count") * 100 / total, 2)).show(5)

    base = clean.select("trip_id", "pickup_zone", "fare")

    # Skew-lu variant: bir zonanın bütün sətirləri bir task-a düşür
    normal = (base.repartition("pickup_zone").groupBy("pickup_zone")
                  .agg(F.count("*").alias("trips"), F.sum("fare").alias("revenue")))
    timed("addım 4 - skew", lambda: run(normal))

    # Salting: 1-ci mərhələ (zona, salt), 2-ci mərhələ (zona)
    salted = base.withColumn("salt", F.pmod(F.col("trip_id"), F.lit(16)))
    stage1 = (salted.repartition("pickup_zone", "salt").groupBy("pickup_zone", "salt")
                    .agg(F.count("*").alias("c"), F.sum("fare").alias("s")))
    final = stage1.groupBy("pickup_zone").agg(F.sum("c").alias("trips"), F.sum("s").alias("revenue"))
    timed("addım 4 - salting", lambda: run(final))

    diff = (normal.join(final.selectExpr("pickup_zone", "trips t2", "revenue r2"), "pickup_zone", "full")
                  .filter("trips IS NULL OR t2 IS NULL OR trips <> t2 OR abs(revenue - r2) > 0.01").count())
    print("Fərqli nəticə sayı (0 olmalıdır):", diff)

    print("Skew-lu partition paylanması:")
    (base.repartition("pickup_zone").groupBy(F.spark_partition_id().alias("p"))
         .count().orderBy(F.desc("count")).show(5))
    print("Salting sonrası:")
    (salted.repartition("pickup_zone", "salt").groupBy(F.spark_partition_id().alias("p"))
           .count().orderBy(F.desc("count")).show(5))

elif STEP == 5:
    run(joined())  # isinmə
    for n in (200, 8):
        spark.conf.set("spark.sql.shuffle.partitions", str(n))
        timed(f"shuffle.partitions={n}", lambda: run(agg(joined())))

    spark.conf.set("spark.sql.shuffle.partitions", "8")
    df = joined()
    q1 = df.groupBy("district").agg(F.sum("fare"))
    q2 = df.groupBy("day").agg(F.count("*"))
    timed("cache-siz, 2 aqreqasiya", lambda: (run(q1), run(q2)))

    df = joined().cache()
    q1 = df.groupBy("district").agg(F.sum("fare"))
    q2 = df.groupBy("day").agg(F.count("*"))
    timed("cache ilə, 2 aqreqasiya (cache qurulması daxil)", lambda: (run(q1), run(q2)))
    timed("cache hazır olanda, 2 aqreqasiya", lambda: (run(q1), run(q2)))

elif STEP == 6:
    out = "out/daily"
    res = agg(joined())
    timed("parquet yazma", lambda: res.repartition("day").write.mode("overwrite")
          .partitionBy("day").parquet(out))
    print("Qovluq sayı:", len(glob.glob(f"{out}/day=*")))
    print("Fayl sayı:", len(glob.glob(f"{out}/day=*/*.parquet")))

    one = spark.read.parquet(out).filter(F.col("day") == "2026-02-10")
    one.explain("formatted")
    one.show()

    timed("Spark aqreqasiya", lambda: agg(joined()).collect())

    import duckdb
    q = f"""
        SELECT z.district, CAST(t.pickup_ts AS DATE) AS day, COUNT(*) AS trips,
               ROUND(SUM(t.fare), 2) AS revenue, ROUND(AVG(t.distance_km), 3) AS avg_km
        FROM read_parquet('trips_{SID}/*.parquet') t
        LEFT JOIN read_csv_auto('zones_{SID}.csv') z ON t.pickup_zone = z.zone_id
        WHERE t.fare > 0 AND t.distance_km > 0
        GROUP BY 1, 2"""
    rows = timed("DuckDB aqreqasiya", lambda: duckdb.sql(q).fetchall())
    print("DuckDB sətir:", len(rows), "| Spark sətir:", agg(joined()).count())

sys.stdout.flush()
input("\nSpark UI: http://localhost:4040 — screenshot çək, sonra Enter bas...")
spark.stop()
