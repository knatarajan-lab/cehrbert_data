import os
import tempfile
import unittest

from cehrbert_data.tools.download_omop_tables import create_spark_session, download_omop_tables


class DownloadOmopTablesTest(unittest.TestCase):

    def test_datetimes_are_kept_as_in_the_database(self):
        java = create_spark_session().sparkContext._jvm.java
        java.util.TimeZone.setDefault(java.util.TimeZone.getTimeZone("America/New_York"))
        spark = create_spark_session()
        self.addCleanup(spark.stop)

        # Derby comes with spark
        folder = tempfile.mkdtemp()
        url = f"jdbc:derby:{folder}/db;create=true"
        java.lang.System.setProperty("derby.stream.error.file", os.path.join(folder, "derby.log"))
        java.lang.Class.forName("org.apache.derby.jdbc.EmbeddedDriver")
        connection = java.sql.DriverManager.getConnection(url)
        statement = connection.createStatement()
        statement.execute("CREATE TABLE visit (visit_start_datetime TIMESTAMP, visit_start_date DATE)")
        statement.execute("INSERT INTO visit VALUES ('2020-07-10 23:59:00', '2020-07-10')")
        connection.close()

        download_omop_tables("visit", {"base_url": url, "user": "app", "password": "app"}, folder, spark)

        visit = spark.read.parquet(os.path.join(folder, "visit"))
        self.assertEqual(
            ("2020-07-10 23:59:00", "2020-07-10", "2020-07-10"),
            tuple(visit.selectExpr(
                "CAST(visit_start_datetime AS STRING)",
                "CAST(CAST(visit_start_datetime AS DATE) AS STRING)",
                "CAST(visit_start_date AS STRING)",
            ).first())
        )


if __name__ == "__main__":
    unittest.main()
