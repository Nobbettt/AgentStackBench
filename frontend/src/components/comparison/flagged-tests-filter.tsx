import flaggedTasks from "@/data/flagged-tasks.json";

export function FlaggedTestsFilter({
  checked,
  onChange,
  flaggedCount,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  flaggedCount: number;
}) {
  const inputId = "exclude-flagged-tests";
  const helpId = "exclude-flagged-tests-help";
  const taskNoun = flaggedCount === 1 ? "task" : "tasks";

  return (
    <div className="flex flex-col gap-1 border-t pt-3">
      <div className="flex flex-wrap items-center gap-x-2 text-sm">
        <label htmlFor={inputId} className="flex items-center gap-2 font-medium">
          <input
            id={inputId}
            type="checkbox"
            className="h-4 w-4 accent-primary"
            checked={checked}
            onChange={(event) => onChange(event.target.checked)}
            aria-describedby={helpId}
          />
          Exclude tasks with flagged tests
        </label>
        <span className="text-muted-foreground">
          {checked ? `(removed ${flaggedCount} ${taskNoun})` : `(${flaggedCount} ${taskNoun} would be removed)`}
        </span>
      </div>
      <p id={helpId} className="text-xs leading-5 text-muted-foreground">
        Flags come from AI judges in an external study, covering only SWE-bench Verified and SWE-bench Pro. Multi-SWE-Bench and
        SWE-PolyBench are unaudited, so they are not known to be clean.{" "}
        <a href={flaggedTasks.paperUrl} target="_blank" rel="noreferrer" className="underline underline-offset-2 hover:text-foreground">
          Read the paper
        </a>
        .
      </p>
    </div>
  );
}
