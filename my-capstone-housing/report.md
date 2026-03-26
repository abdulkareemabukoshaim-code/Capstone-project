# Ames Housing Price Analysis — Capstone Report

**Dataset:** Ames Housing Dataset (2,930 house sales, 82 columns)  
**Bootcamp:** ML Foundations  

---

## 1. Introduction

For this project I used the Ames Housing dataset, which contains records of 2,930 residential property sales in Ames, Iowa between 2006 and 2010. Each record includes 82 features covering the physical characteristics of the property (lot size, living area, basement area, garage size), quality ratings (overall quality, kitchen quality, exterior quality), neighbourhood, and the final sale price.

The central question I wanted to answer was: **which features most strongly drive house sale prices in Ames, Iowa?** Secondary questions included: Does overall quality rating outweigh raw size as a price driver? Do newer homes always sell for more than older ones? And can a simple price-per-square-foot measure reveal which neighbourhoods offer better value?

---

## 2. Data Cleaning Summary

The Ames dataset has several well-known data quality issues that required careful handling.

**Missing values** were the most complex problem. The dataset has 82 columns and many of them had missing values, but a crucial distinction was needed: for columns like `Pool QC`, `Alley`, `Fence`, `Fireplace Qu`, and all the Garage and Basement quality columns, a missing value does not mean "data was not collected" — it means "this feature does not exist on this property" (no pool, no alley, no garage, etc.). Blindly filling these with the mode would be wrong. Instead, I filled them with the string `'None'` to explicitly encode their absence.

For `Lot Frontage` (490 missing values, about 17%), I filled each missing value with the **median Lot Frontage of homes in the same Neighbourhood**. This is more accurate than a global median because lot sizes vary significantly across different areas of Ames.

`Mas Vnr Area` (masonry veneer area) was filled with 0 for the same reason as the quality columns — if a house has no masonry veneer, its area is genuinely zero.

**Data type errors** were also present. `MS SubClass` is stored as an integer but encodes categorical building types (e.g. 20 = 1-story built after 1946). `Overall Qual` and `Mo Sold` were similarly stored as plain integers but represent categories with no continuous meaning. All three were converted to proper category types.

**Outliers** were found in SalePrice — a small number of very expensive properties had prices well above the bulk of the distribution. These were capped at the 99th percentile ($383,000), which removed the extreme tail while retaining all rows.

After cleaning, all 2,930 rows were retained, all key columns were free of missing values, and the data types were correct.

---

## 3. Feature Engineering Summary

Seven new features were created:

**One-hot encoded Neighborhood and House Style** so that these nominal text columns could be used in correlation analysis and future models, without implying a false numeric ordering between areas or building styles.

**OverallQual_ord** encodes the existing 1–10 quality rating as an integer, allowing it to be used directly in numeric calculations and correlation analysis.

**Scaled Gr Liv Area and Total Bsmt SF** using StandardScaler (mean=0, std=1). This prevents the much larger square footage numbers from visually and numerically dominating the smaller-valued columns.

**price_per_sqft**: SalePrice divided by Gr Liv Area (with safe division to avoid dividing by zero). This normalises price by size, revealing which homes or neighbourhoods are expensive per square foot rather than simply because they are large.

**House_Age**: the number of years between when the house was built (`Year Built`) and when it was sold (`Yr Sold`), clipped at 0 to prevent negatives from any data entry issues. This captures property age at point of sale more directly than the raw year columns.

**Qual_x_Area**: the interaction feature of `OverallQual_ord` × `Gr Liv Area`. A large, high-quality home should be worth much more than either a large low-quality home or a small high-quality home — this product feature captures that combined effect.

**SalePrice_log**: a log transform of SalePrice using `np.log1p()`. The skewness dropped from 1.76 to near-zero after transformation, making the distribution much more symmetric and suitable for linear analysis.

**Age_Group**: houses were binned into four life-stage groups — New (0–10 years), Recent (11–30 years), Established (31–60 years), and Old (60+ years). This captures the non-linear relationship between age and price, where the gap between a 5-year-old and a 15-year-old home matters more than the gap between a 60-year-old and a 70-year-old home.

---

## 4. Key Findings

**Finding 1 — Overall Quality is the single strongest predictor of sale price.**  
The groupby bar chart (Chart 5) shows that mean SalePrice rises monotonically and steeply from quality level 1 to level 10. A quality-10 home sells for roughly 3.5× the price of a quality-5 home on average. The correlation heatmap (Chart 3) confirms that `OverallQual_ord` and `Qual_x_Area` are the top two features correlated with SalePrice. This tells us that a buyer's subjective quality perception — capturing condition, finishes, and materials — is a more reliable price signal than raw square footage alone.

**Finding 2 — Living area and quality interact: size matters more at higher quality levels.**  
The scatter plot (Chart 4) shows a clear positive trend between Gr Liv Area and SalePrice, but the colour coding by quality reveals that the slope is steeper for high-quality homes. For homes rated 8–10 (yellow/light green dots), adding 500 sq ft corresponds to a much larger price jump than for homes rated 4–6 (dark purple dots). This validates the interaction feature `Qual_x_Area` as a meaningful engineered column — neither dimension alone tells the full story.

**Finding 3 — New homes command a significant premium, but old homes show high variability.**  
The grouped boxplot (Chart 2) shows that 'New' homes (under 10 years old) have the highest median price and the widest spread, reflecting the premium on modern construction and features. 'Old' homes (60+ years) have the lowest median price, but their interquartile range is wide — some historic or well-maintained older properties still sell for above the market median. This suggests that age group alone is insufficient; it would need to be combined with condition and quality ratings to fully explain the old-home price variability.

---

## 5. What I Would Do Next

If I had more time, I would explore three directions:

1. **Build a prediction model** — with clean features and strong correlations already identified, the logical next step is to train a gradient boosting model (like XGBoost) on the engineered features and evaluate prediction accuracy using cross-validation. The quality and size features suggest a model could achieve a low RMSE.

2. **Neighbourhood deep-dive** — the one-hot encoded neighbourhood columns were not individually analysed in the EDA phase. A follow-up notebook could rank neighbourhoods by mean price-per-sqft and identify which areas offer unexpectedly high or low value relative to the property's physical characteristics.

3. **Temporal analysis** — the dataset covers 2006–2010, spanning the US housing market crash of 2008. Comparing sale prices and volumes by year could reveal whether Ames was insulated from or affected by the national downturn, which would be an interesting real-world context for the data.

---

*This report covers all three phases of the ML Foundations Capstone Project. All notebooks are in the `my-capstone/` folder and run from top to bottom without errors.*
