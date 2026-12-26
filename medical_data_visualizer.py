
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# 1. Import the medical dataset
df = pd.read_csv('medical_examination.csv')


# 2. Calculate BMI and identify overweight patients
df['overweight'] = (
    df['weight'] / (df['height'] / 100) ** 2 > 25
).astype(int)


# 3. Normalize cholesterol and glucose values
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4. Draw categorical plot
def draw_cat_plot():

    # 5. Convert data into long format
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'active',
            'alco',
            'cholesterol',
            'gluc',
            'overweight',
            'smoke'
        ]
    )

    # 6. Group and count categorical values
    df_cat = (
        df_cat.groupby(['cardio', 'variable', 'value'])
        .size()
        .reset_index(name='total')
    )

    # 7. Create categorical bar plots
    cat_plot = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar'
    )

    # 8. Get the figure
    fig = cat_plot.figure

    # 9. Save and return the figure
    fig.savefig('catplot.png')
    return fig


# 10. Draw correlation heatmap
def draw_heat_map():

    # 11. Clean the dataset
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Calculate the correlation matrix
    corr = df_heat.corr()

    # 13. Generate a mask for the upper triangle
    mask = np.triu(
        np.ones_like(corr, dtype=bool)
    )

    # 14. Initialize the matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # 15. Draw the correlation heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.5},
        vmax=0.3,
        ax=ax
    )

    # 16. Save and return the figure
    fig.savefig('heatmap.png')
    return fig
