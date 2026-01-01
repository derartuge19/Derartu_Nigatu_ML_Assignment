import { NextResponse } from 'next/server';

export async function GET() {
  try {
    const sources = [
      'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
      'https://raw.githubusercontent.com/uiuc-cse/data-fa14/gh-pages/data/iris.csv',
    ];

    let lastError: unknown = null;

    for (const url of sources) {
      try {
        const response = await fetch(url, {
          cache: 'no-store',
          headers: {
            'User-Agent': 'Mozilla/5.0',
            'Accept': 'text/plain,text/csv,*/*',
          },
        });

        if (!response.ok) {
          throw new Error(`Failed to fetch dataset from ${url} (status ${response.status})`);
        }

        const data = await response.text();
        return NextResponse.json({ data });
      } catch (err) {
        lastError = err;
      }
    }

    throw lastError ?? new Error('Failed to fetch dataset');
  } catch (error) {
    console.error('Error fetching Iris dataset:', error);
    return NextResponse.json(
      { error: 'Failed to fetch dataset' },
      { status: 500 }
    );
  }
}
