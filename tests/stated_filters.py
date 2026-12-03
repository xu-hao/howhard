"""Test helper: the stated values an ordinal filter, an order with two cut points, implies.

Scenarios written before stated filters gave an order with cut points. Stating the values the
ordinal prior derived from them (``prior_cdf``, still used to read v6 and older receipts) keeps
each scenario's order, band and probabilities.
"""

from howhard.capability import prior_cdf


def from_ordinal(order, lower, upper, policy):
    return {"P_clear": prior_cdf({"order": order, "lower": lower, "upper": upper}, policy)}
