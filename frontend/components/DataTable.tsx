export function DataTable({
  columns,
  rows,
  highlightMaxCols = [],
}: {
  columns: string[];
  rows: Record<string, unknown>[];
  highlightMaxCols?: string[];
}) {
  const maxByCol: Record<string, number> = {};
  highlightMaxCols.forEach((col) => {
    const values = rows.map((r) => Number(r[col])).filter((v) => !Number.isNaN(v));
    if (values.length) maxByCol[col] = Math.max(...values);
  });

  return (
    <div className="overflow-x-auto rounded-lg border border-black/10 dark:border-white/15">
      <table className="w-full text-sm">
        <thead>
          <tr className="bg-zinc-100 dark:bg-zinc-800">
            {columns.map((c) => (
              <th key={c} className="text-left px-3 py-2 font-medium whitespace-nowrap">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t border-black/5 dark:border-white/10">
              {columns.map((c) => {
                const isMax = highlightMaxCols.includes(c) && Number(row[c]) === maxByCol[c];
                return (
                  <td
                    key={c}
                    className={`px-3 py-2 whitespace-nowrap ${isMax ? "bg-green-100 dark:bg-green-900/40 font-medium" : ""}`}
                  >
                    {String(row[c] ?? "")}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
