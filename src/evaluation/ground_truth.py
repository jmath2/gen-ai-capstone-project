# Ground-truth answer generation for evaluation.

from typing import Dict, List

# Construct ground-truth QA pairs for evaluation.
def build_ground_truth_examples(stats: Dict, insights: Dict) -> List[Dict[str, str]]:
   
    product_stats = stats["product_stats"]
    region_stats = stats["region_stats"]

    best_product = insights["best_product"]
    best_region = insights["best_region"]

    examples = [
        {
            "query": "Which region stands out as the top earner in overall revenue?",
            "answer": (
                f"The {best_region} region leads all others in total revenue, "
                f"bringing in ${region_stats.loc[best_region, 'Total_Sales']:,.2f}. "
                f"This accounts for {region_stats.loc[best_region, 'Revenue_Share']}% of company-wide sales."
        ),
        },
        {
            "query": "Which product is the leading contributor to total sales?",
            "answer": (
                f"The top‑performing product is {best_product}, generating "
                f"${product_stats.loc[best_product, 'Total_Sales']:,.2f} in revenue, "
                f"which represents {product_stats.loc[best_product, 'Revenue_Share']}% of overall sales."
            ),
        },
        {
            "query": "What is the overall average customer satisfaction rating across all records?",
            "answer": (
                f"The average satisfaction score across the full dataset is "
                f"{insights['avg_satisfaction']:.2f} out of 5.0."
            ),
        },
        {
            "query": "What is the median sales amount per transaction?",
            "answer": (
                f"The median sales value per transaction is "
                f"${insights['median_sales']:,.2f}."
            ),
        },
        {
            "query": "Which product has the lowest total revenue?",
            "answer": (
                f"The lowest‑performing product is {insights['worst_product']}, "
                f"with total revenue of "
                f"${product_stats.loc[insights['worst_product'], 'Total_Sales']:,.2f}."
            ),
        },
        {
            "query": "Which region underperforms the most in total sales?",
            "answer": (
                f"The {insights['worst_region']} region has the lowest revenue, totaling "
                f"${region_stats.loc[insights['worst_region'], 'Total_Sales']:,.2f}."
            ),
        },
       {
            "query": "What is the overall average sales amount per transaction?",
            "answer": (
                f"The mean sales amount across all transactions comes out to "
                f"${insights['avg_sales']:,.2f}."
            ),
        },

    ]


    return examples
