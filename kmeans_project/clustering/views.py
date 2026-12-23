
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import io
import base64
import csv
from pathlib import Path

from django.shortcuts import render
from django.http import HttpResponse
from django.contrib import messages

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def dashboard(request):

    context = {'result': None}

    if request.method == 'POST':

        uploaded_file = request.FILES.get('dataset')
        k = request.POST.get('clusters', 3)

        try:

            # STEP 1: Validate K
            k = int(k)

            if k < 2 or k > 10:
                raise ValueError("Choose K between 2 and 10")

            # STEP 2: Read dataset
            if uploaded_file:

                if not uploaded_file.name.lower().endswith('.csv'):
                    raise ValueError("Upload only CSV files")

                df = pd.read_csv(uploaded_file)

            else:
                sample_path = (
                    Path(__file__).resolve().parent.parent
                    / 'sample_data'
                    / 'mall_coustemer.csv'
                )
                df = pd.read_csv(sample_path)

            # STEP 3: Select features
            if (
                'AnnualIncome' in df.columns
                and 'SpendingScore' in df.columns
            ):

                features = df[
                    ['AnnualIncome', 'SpendingScore']
                ].copy()

            else:

                numeric_df = df.select_dtypes(
                    include='number'
                )

                # Ignore ID columns
                numeric_df = numeric_df.drop(
                    columns=[
                        c for c in numeric_df.columns
                        if c.strip().lower() in [
                            'id',
                            'customerid',
                            'customer_id',
                            'serialno'
                        ]
                    ],
                    errors='ignore'
                )

                if numeric_df.shape[1] < 2:
                    raise ValueError(
                        "At least two numeric features required"
                    )

                features = numeric_df.iloc[:, :2].copy()

            # STEP 4: Handle missing values
            features = features.dropna()

            if len(features) <= k:
                raise ValueError(
                    "Valid rows must be greater than K"
                )

            # STEP 5: Feature scaling
            scaler = StandardScaler()

            scaled_features = scaler.fit_transform(features)

            # STEP 6: Apply K-Means
            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

            clusters = model.fit_predict(scaled_features)

            # STEP 7: Calculate silhouette score
            if len(set(clusters)) > 1:

                score = silhouette_score(
                    scaled_features,
                    clusters
                )

            else:
                score = 0

            # STEP 8: Prepare results
            features['Cluster'] = clusters

            cluster_counts = (
                features['Cluster']
                .value_counts()
                .sort_index()
                .to_dict()
            )

            # STEP 9: Create graph
            plt.figure(figsize=(9, 6))

            plt.scatter(
                features.iloc[:, 0],
                features.iloc[:, 1],
                c=clusters,
                cmap='viridis',
                s=70
            )

            plt.xlabel(features.columns[0])
            plt.ylabel(features.columns[1])

            plt.title('K-Means Customer Clustering')

            plt.colorbar(label='Cluster')

            plt.grid(alpha=0.3)

            plt.tight_layout()

            # STEP 10: Convert graph into Base64
            buffer = io.BytesIO()

            plt.savefig(
                buffer,
                format='png',
                bbox_inches='tight'
            )

            buffer.seek(0)

            graph = base64.b64encode(
                buffer.getvalue()
            ).decode('utf-8')

            plt.close()

            buffer.close()

            # STEP 11: Send results to HTML
            context = {
                'result': {
                    'total': len(features),
                    'clusters': k,
                    'score': round(score, 4),
                    'counts': cluster_counts,
                    'chart': graph,
                    'columns': list(features.columns),
                    'rows': features.head(50).reset_index(drop=True).to_dict('records')
                }
            }

        except Exception as e:

            messages.error(request, str(e))

    return render(
        request,
        'dashboard.html',
        context
    )


# Download sample CSV dataset

def download_sample(request):

    response = HttpResponse(
        content_type='text/csv'
    )

    response['Content-Disposition'] = (
        'attachment; filename="mall_customers.csv"'
    )

    writer = csv.writer(response)

    writer.writerow([
        'CustomerID',
        'Age',
        'AnnualIncome',
        'SpendingScore'
    ])

    for i in range(1, 21):

        writer.writerow([
            i,
            18 + (i * 7) % 48,
            20 + (i * 13) % 110,
            15 + (i * 17) % 85
        ])

    return response
