"use client";

import React, { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, Inbox } from "lucide-react";

export interface ExecutiveColumn<T> {
  key: string;
  header: string;
  align?: "start" | "center" | "end";
  numeric?: boolean;
  sortable?: boolean;
  sortValue?: (row: T) => number | string;
  width?: string;
  render: (row: T, index: number) => React.ReactNode;
}

export interface ExecutiveTableProps<T> {
  columns: ExecutiveColumn<T>[];
  rows: T[];
  rowKey: (row: T, index: number) => string;
  onRowClick?: (row: T) => void;
  selectedRowKey?: string | null;
  emptyMessage?: string;
  density?: "compact" | "comfortable";
  maxHeight?: string | number;
  loading?: boolean;
  ariaLabel?: string;
  className?: string;
}

export function ExecutiveTable<T>({
  columns,
  rows,
  rowKey,
  onRowClick,
  selectedRowKey,
  emptyMessage = "داده‌ای برای نمایش در این بازه یافت نشد.",
  density = "compact",
  maxHeight,
  loading = false,
  ariaLabel = "جدول داده‌های تحلیلی",
  className = "",
}: ExecutiveTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

  const sortedRows = useMemo(() => {
    if (!sortKey) return rows;
    const col = columns.find((c) => c.key === sortKey);
    if (!col || !col.sortValue) return rows;
    const copy = [...rows];
    copy.sort((a, b) => {
      const va = col.sortValue!(a);
      const vb = col.sortValue!(b);
      let cmp = 0;
      if (typeof va === "number" && typeof vb === "number") {
        cmp = va - vb;
      } else {
        cmp = String(va).localeCompare(String(vb), "fa");
      }
      return sortDir === "asc" ? cmp : -cmp;
    });
    return copy;
  }, [rows, columns, sortKey, sortDir]);

  const toggleSort = (col: ExecutiveColumn<T>) => {
    if (!col.sortable || !col.sortValue) return;
    if (sortKey !== col.key) {
      setSortKey(col.key);
      setSortDir("desc");
    } else if (sortDir === "desc") {
      setSortDir("asc");
    } else {
      setSortKey(null);
    }
  };

  const cellPad = density === "compact" ? "px-3 py-2 text-[11.5px]" : "px-4 py-3 text-[12px]";
  const headerPad = density === "compact" ? "px-3 py-2 text-[10.5px]" : "px-4 py-2.5 text-[11px]";

  const alignClass = (col: ExecutiveColumn<T>) => {
    if (col.align === "center") return "text-center";
    if (col.align === "end" || col.numeric) return "text-end";
    return "text-start";
  };

  if (loading) {
    return (
      <div
        className={`rounded-[var(--radius-md)] border border-[var(--border-hairline)] overflow-hidden ${className}`}
      >
        <div className="divide-y divide-[var(--border-hairline)]">
          {[0, 1, 2, 3, 4].map((idx) => (
            <div key={idx} className="h-10 px-3 flex items-center gap-3 glass-shimmer">
              <div className="h-2.5 w-28 rounded-full bg-[var(--border-hairline)]" />
              <div className="h-2.5 flex-1 rounded-full bg-[var(--border-hairline)]" />
              <div className="h-2.5 w-16 rounded-full bg-[var(--border-hairline)]" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (sortedRows.length === 0) {
    return (
      <div
        className={`rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] py-8 px-4 flex flex-col items-center justify-center gap-2 text-center ${className}`}
      >
        <Inbox className="h-6 w-6 text-[var(--text-muted)]" />
        <p className="text-[12px] font-semibold text-[var(--text-muted)]">{emptyMessage}</p>
      </div>
    );
  }

  return (
    <div
      className={`rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] overflow-auto glass-scroll ${className}`}
      style={maxHeight ? { maxHeight } : undefined}
    >
      <table className="w-full border-collapse" aria-label={ariaLabel}>
        <thead className="sticky top-0 z-10 bg-[var(--bg-surface-elevated)] backdrop-blur-md border-b border-[var(--border-hairline)]">
          <tr>
            {columns.map((col) => {
              const isSorted = sortKey === col.key;
              return (
                <th
                  key={col.key}
                  scope="col"
                  style={col.width ? { width: col.width } : undefined}
                  className={`${headerPad} ${alignClass(col)} font-bold text-[var(--text-muted)] whitespace-nowrap select-none`}
                >
                  {col.sortable && col.sortValue ? (
                    <button
                      type="button"
                      onClick={() => toggleSort(col)}
                      className="inline-flex items-center gap-1 hover:text-[var(--text-primary)] transition-colors duration-[var(--duration-fast)] cursor-pointer"
                    >
                      <span>{col.header}</span>
                      {isSorted ? (
                        sortDir === "asc" ? (
                          <ArrowUp className="h-3 w-3 text-[var(--brand-accent)]" />
                        ) : (
                          <ArrowDown className="h-3 w-3 text-[var(--brand-accent)]" />
                        )
                      ) : (
                        <ArrowUpDown className="h-3 w-3 opacity-45" />
                      )}
                    </button>
                  ) : (
                    col.header
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-hairline)]">
          {sortedRows.map((row, index) => {
            const key = rowKey(row, index);
            const selected = selectedRowKey === key;
            return (
              <tr
                key={key}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={`transition-colors duration-[var(--duration-fast)] ${
                  onRowClick ? "cursor-pointer" : ""
                } ${
                  selected
                    ? "bg-[var(--brand-accent-soft)]"
                    : "hover:bg-[var(--bg-surface-hover)]"
                }`}
              >
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={`${cellPad} ${alignClass(col)} text-[var(--text-primary)] ${
                      col.numeric ? "tabular-num font-semibold" : ""
                    }`}
                  >
                    {col.render(row, index)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
