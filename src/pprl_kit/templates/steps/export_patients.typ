== #step[$letter.] Export your patient file$covers

Prepare a script that exports $patients_exported to a secure place outside your workspace, then copies the export to $patients in your workspace. $patients_deleted

Name each column below exactly as it is here. You may leave other columns in the file: pprl leaves them out, and names them.

#table(
  columns: (auto, 1fr),
  table.header([Column], [What it holds]),
$patient_columns
)
