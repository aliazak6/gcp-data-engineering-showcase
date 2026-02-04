/**
 * Level Move Prediction – lightweight trigger
 * Menu > Predict Move Count → posts to Cloud Function
 */

const RANGES = {
  LEVEL_INPUT: 'Level Input',
  CONTROL_OUTPUT: 'Control',
  TRIGGER_CELL: 'Control!B1',
  STATUS_CELL: 'Control!B2',
  MESSAGE_CELL: 'Control!B3',
};

function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('Prediction')
    .addItem('Predict Move Count', 'triggerPrediction')
    .addToUi();
}

function triggerPrediction() {
  const ss = SpreadsheetApp.getActive();
  const url = PropertiesService.getScriptProperties().getProperty('CLOUD_FUNCTION_URL');
  const secretToken = PropertiesService.getScriptProperties().getProperty('SECRET_TOKEN');
  if (!url) {
    alert_('Configuration Error', 'Set script property CLOUD_FUNCTION_URL first.');
    return;
  }
  if (!secretToken) {
    alert_('Configuration Error', 'Set script property SECRET_TOKEN first.');
    return;
  }

  const levelSheet = ss.getSheetByName(RANGES.LEVEL_INPUT);
  const controlSheet = ss.getSheetByName(RANGES.CONTROL_OUTPUT)
  const controlCell = ss.getRange(RANGES.TRIGGER_CELL);
  const statusCell = ss.getRange(RANGES.STATUS_CELL);
  if (!levelSheet || !controlCell || !statusCell) {
    alert_('Setup Error', 'Make sure Level Input + Control sheets exist.');
    return;
  }

  const rows = levelSheet.getRange(2, 1, levelSheet.getLastRow() - 1, 2).getValues();
  const invalid = rows.findIndex(([level, rate]) =>
    !Number.isFinite(level) || !Number.isFinite(rate) || rate < 1 || rate > 5);
  if (invalid >= 0) {
    alert_('Invalid Input', `Row ${invalid + 2}: level and try rate must be numeric; try rate 1–5.`);
    return;
  }

  const triggerId = (Number(controlCell.getValue()) || 0) + 1;
  controlCell.setValue(triggerId);
  statusCell.setValue(new Date());
  controlSheet.getRange(RANGES.MESSAGE_CELL).setValue(`Prediction ${triggerId} queued…`);

  const payload = JSON.stringify({ trigger_number: triggerId, spreadsheet_id: ss.getId() });
  try {
    const response = UrlFetchApp.fetch(url, {
      method: 'post',
      contentType: 'application/json',
      payload,
      headers: {
        'X-Secret-Token': secretToken
      },
      muteHttpExceptions: true,
    });
    if (response.getResponseCode() === 200) {
      controlSheet.getRange(RANGES.MESSAGE_CELL).setValue(`Prediction ${triggerId} is queued`);
    } else {
      throw new Error(`HTTP ${response.getResponseCode()}: ${response.getContentText()}`);
    }
  } catch (err) {
    controlCell.setValue(triggerId - 1); // roll back counter
    controlSheet.getRange(RANGES.MESSAGE_CELL).setValue(`Prediction failed: ${err.message}`);
    alert_('Trigger Failed', err.message);
  }
}

function alert_(title, message) {
  SpreadsheetApp.getUi().alert(title, message, SpreadsheetApp.getUi().ButtonSet.OK);
}
