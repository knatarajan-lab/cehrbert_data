import unittest
from datetime import date

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from cehrbert_data.decorators import AttType, DeathEventDecorator
from cehrbert_data.utils.spark_utils import drop_events_after_death


class DeathEventsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder.appName("DeathEventsUnitTest").getOrCreate()
        cls.death = cls.spark.createDataFrame(
            [(1, date(2020, 1, 31)), (2, date(2019, 12, 30))], "person_id long, death_date date"
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_death_tokens_have_the_death_date(self):
        # Both last visits end on 2020-01-01. Patient 1 dies 30 days later, patient 2 was recorded dead before
        events = self.spark.createDataFrame(
            [(p, p, "[VE]", p, 1, date(2020, 1, 1)) for p in (1, 2)],
            "person_id long, cohort_member_id long, standard_concept_id string, visit_occurrence_id long, "
            "visit_rank_order int, date date",
        ).withColumn("datetime", F.to_timestamp(F.lit("2020-01-01 23:59:00")))
        for column in DeathEventDecorator.get_required_columns() - set(events.columns):
            events = events.withColumn(column, F.lit(0))

        # Formatted by Spark, because collect() converts the times to the time zone of the machine
        tokens = DeathEventDecorator(self.death, AttType.DAY).decorate(events).where("visit_rank_order > 1").select(
            "person_id", "standard_concept_id", F.date_format("datetime", "yyyy-MM-dd HH:mm").alias("time")
        )
        actual = {(row["person_id"], row["standard_concept_id"]): row["time"] for row in tokens.collect()}
        self.assertEqual(actual, {
            (1, "D30"): "2020-01-31 00:00", (1, "[VS]"): "2020-01-31 00:00",
            (1, "[DEATH]"): "2020-01-31 23:59", (1, "[VE]"): "2020-01-31 23:59",
            (2, "D0"): "2020-01-01 00:00", (2, "[VS]"): "2020-01-01 00:00",
            (2, "[DEATH]"): "2020-01-01 23:59", (2, "[VE]"): "2020-01-01 23:59",
        })

    def test_events_after_the_day_of_death_are_dropped(self):
        events = self.spark.createDataFrame(
            [(1, "same day", date(2020, 1, 31)), (1, "after", date(2020, 2, 1)), (3, "alive", date(2022, 1, 1))],
            "person_id long, standard_concept_id string, date date",
        )
        kept = {row["standard_concept_id"] for row in drop_events_after_death(events, self.death).collect()}
        self.assertEqual(kept, {"same day", "alive"})


if __name__ == "__main__":
    unittest.main()
