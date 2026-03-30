"""
Local File-Based Database for Medical Image Analysis System
Works without MongoDB - stores data in JSON files locally
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
import uuid
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database directory
DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "local_db")


class LocalDatabase:
    """
    Local File-Based Database Manager
    Stores data in JSON files - works without any external database
    """
    
    def __init__(self):
        """Initialize local database"""
        self.db_dir = DB_DIR
        self.connected = False
        self._init_database()
    
    def _init_database(self):
        """Initialize database directory and files"""
        try:
            # Create database directory
            os.makedirs(self.db_dir, exist_ok=True)
            
            # Initialize collection files
            self.collections = {
                "patients": os.path.join(self.db_dir, "patients.json"),
                "analyses": os.path.join(self.db_dir, "analyses.json"),
                "reports": os.path.join(self.db_dir, "reports.json"),
                "statistics": os.path.join(self.db_dir, "statistics.json"),
                "audit_logs": os.path.join(self.db_dir, "audit_logs.json")
            }
            
            # Create empty files if they don't exist
            for name, filepath in self.collections.items():
                if not os.path.exists(filepath):
                    self._save_collection(name, [])
            
            # Initialize statistics if not exists
            stats_file = self.collections["statistics"]
            if os.path.exists(stats_file):
                stats = self._load_collection("statistics")
                if not stats:
                    self._save_collection("statistics", [{
                        "total_scans": 0,
                        "normal_findings": 0,
                        "abnormal_findings": 0,
                        "last_updated": datetime.now().isoformat()
                    }])
            
            self.connected = True
            logger.info(f"✅ Local database initialized at: {self.db_dir}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize local database: {str(e)}")
            self.connected = False
    
    def _load_collection(self, collection_name: str) -> List[Dict]:
        """Load a collection from JSON file"""
        try:
            filepath = self.collections.get(collection_name)
            if filepath and os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return []
        except Exception as e:
            logger.error(f"Error loading collection {collection_name}: {e}")
            return []
    
    def _save_collection(self, collection_name: str, data: List[Dict]):
        """Save a collection to JSON file"""
        try:
            filepath = self.collections.get(collection_name)
            if filepath:
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, default=str)
                return True
        except Exception as e:
            logger.error(f"Error saving collection {collection_name}: {e}")
        return False
    
    def is_connected(self) -> bool:
        """Check if database is connected"""
        return self.connected
    
    # ========== PATIENT OPERATIONS ==========
    
    def add_patient(self, patient_data: Dict) -> Optional[str]:
        """Add a new patient record"""
        try:
            patients = self._load_collection("patients")
            
            # Generate patient ID if not provided
            if "patient_id" not in patient_data:
                patient_data["patient_id"] = f"PAT{datetime.now().strftime('%Y%m%d%H%M%S')}"
            
            patient_data["created_at"] = datetime.now().isoformat()
            patient_data["updated_at"] = datetime.now().isoformat()
            
            patients.append(patient_data)
            self._save_collection("patients", patients)
            
            logger.info(f"✅ Patient added: {patient_data['patient_id']}")
            return patient_data["patient_id"]
            
        except Exception as e:
            logger.error(f"❌ Error adding patient: {e}")
            return None
    
    def get_patient(self, patient_id: str) -> Optional[Dict]:
        """Get patient by ID"""
        try:
            patients = self._load_collection("patients")
            for patient in patients:
                if patient.get("patient_id") == patient_id:
                    return patient
            return None
        except Exception as e:
            logger.error(f"Error getting patient: {e}")
            return None
    
    def get_all_patients(self) -> List[Dict]:
        """Get all patients"""
        return self._load_collection("patients")
    
    # ========== ANALYSIS OPERATIONS ==========
    
    def save_analysis(self, analysis_data: Dict) -> Optional[str]:
        """Save a medical image analysis result"""
        try:
            analyses = self._load_collection("analyses")
            
            # Generate analysis ID
            if "analysis_id" not in analysis_data:
                analysis_data["analysis_id"] = f"ANA{uuid.uuid4().hex[:12].upper()}"
            
            analysis_data["timestamp"] = datetime.now().isoformat()
            
            analyses.append(analysis_data)
            self._save_collection("analyses", analyses)
            
            # Update statistics
            self._update_statistics(analysis_data)
            
            # Log audit
            self.add_audit_log("ANALYSIS_SAVED", {
                "analysis_id": analysis_data["analysis_id"],
                "diagnosis": analysis_data.get("diagnosis", "Unknown")
            })
            
            logger.info(f"✅ Analysis saved: {analysis_data['analysis_id']}")
            return analysis_data["analysis_id"]
            
        except Exception as e:
            logger.error(f"❌ Error saving analysis: {e}")
            return None
    
    def get_analysis(self, analysis_id: str) -> Optional[Dict]:
        """Get analysis by ID"""
        try:
            analyses = self._load_collection("analyses")
            for analysis in analyses:
                if analysis.get("analysis_id") == analysis_id:
                    return analysis
            return None
        except Exception as e:
            logger.error(f"Error getting analysis: {e}")
            return None
    
    def get_patient_analyses(self, patient_id: str) -> List[Dict]:
        """Get all analyses for a patient"""
        try:
            analyses = self._load_collection("analyses")
            return [a for a in analyses if a.get("patient_id") == patient_id]
        except Exception as e:
            logger.error(f"Error getting patient analyses: {e}")
            return []
    
    def get_all_analyses(self) -> List[Dict]:
        """Get all analyses"""
        return self._load_collection("analyses")
    
    def get_recent_analyses(self, limit: int = 10) -> List[Dict]:
        """Get recent analyses"""
        analyses = self._load_collection("analyses")
        # Sort by timestamp descending
        sorted_analyses = sorted(analyses, key=lambda x: x.get("timestamp", ""), reverse=True)
        return sorted_analyses[:limit]
    
    # ========== STATISTICS OPERATIONS ==========
    
    def _update_statistics(self, analysis_data: Dict):
        """Update statistics after an analysis"""
        try:
            stats_list = self._load_collection("statistics")
            if not stats_list:
                stats = {
                    "total_scans": 0,
                    "normal_findings": 0,
                    "abnormal_findings": 0
                }
            else:
                stats = stats_list[0]
            
            stats["total_scans"] = stats.get("total_scans", 0) + 1
            
            diagnosis = analysis_data.get("diagnosis", "").lower()
            if "normal" in diagnosis or "healthy" in diagnosis:
                stats["normal_findings"] = stats.get("normal_findings", 0) + 1
            else:
                stats["abnormal_findings"] = stats.get("abnormal_findings", 0) + 1
            
            stats["last_updated"] = datetime.now().isoformat()
            
            self._save_collection("statistics", [stats])
            
        except Exception as e:
            logger.error(f"Error updating statistics: {e}")
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        try:
            stats_list = self._load_collection("statistics")
            if stats_list:
                stats = stats_list[0]
            else:
                stats = {
                    "total_scans": 0,
                    "normal_findings": 0,
                    "abnormal_findings": 0
                }
            
            # Add additional computed stats
            analyses = self._load_collection("analyses")
            patients = self._load_collection("patients")
            
            stats["total_analyses"] = len(analyses)
            stats["total_patients"] = len(patients)
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {
                "total_scans": 0,
                "normal_findings": 0,
                "abnormal_findings": 0
            }
    
    def increment_scan_count(self, is_normal: bool = True):
        """Increment scan count and normal/abnormal findings"""
        try:
            stats_list = self._load_collection("statistics")
            if not stats_list:
                stats = {
                    "total_scans": 0,
                    "normal_findings": 0,
                    "abnormal_findings": 0
                }
            else:
                stats = stats_list[0]
            
            stats["total_scans"] = stats.get("total_scans", 0) + 1
            
            if is_normal:
                stats["normal_findings"] = stats.get("normal_findings", 0) + 1
            else:
                stats["abnormal_findings"] = stats.get("abnormal_findings", 0) + 1
            
            stats["last_updated"] = datetime.now().isoformat()
            
            self._save_collection("statistics", [stats])
            logger.info(f"✅ Statistics updated: Total={stats['total_scans']}")
            
        except Exception as e:
            logger.error(f"Error incrementing scan count: {e}")
    
    # ========== REPORT OPERATIONS ==========
    
    def save_report(self, report_data: Dict) -> Optional[str]:
        """Save a medical report"""
        try:
            reports = self._load_collection("reports")
            
            if "report_id" not in report_data:
                report_data["report_id"] = f"RPT{uuid.uuid4().hex[:12].upper()}"
            
            report_data["created_at"] = datetime.now().isoformat()
            
            reports.append(report_data)
            self._save_collection("reports", reports)
            
            logger.info(f"✅ Report saved: {report_data['report_id']}")
            return report_data["report_id"]
            
        except Exception as e:
            logger.error(f"❌ Error saving report: {e}")
            return None
    
    def get_report(self, report_id: str) -> Optional[Dict]:
        """Get report by ID"""
        try:
            reports = self._load_collection("reports")
            for report in reports:
                if report.get("report_id") == report_id:
                    return report
            return None
        except Exception as e:
            logger.error(f"Error getting report: {e}")
            return None
    
    # ========== AUDIT LOG OPERATIONS ==========
    
    def add_audit_log(self, action: str, details: Dict = None):
        """Add an audit log entry"""
        try:
            logs = self._load_collection("audit_logs")
            
            log_entry = {
                "log_id": f"LOG{uuid.uuid4().hex[:8].upper()}",
                "action": action,
                "details": details or {},
                "timestamp": datetime.now().isoformat()
            }
            
            logs.append(log_entry)
            
            # Keep only last 1000 logs
            if len(logs) > 1000:
                logs = logs[-1000:]
            
            self._save_collection("audit_logs", logs)
            
        except Exception as e:
            logger.error(f"Error adding audit log: {e}")
    
    def get_audit_logs(self, limit: int = 50) -> List[Dict]:
        """Get recent audit logs"""
        logs = self._load_collection("audit_logs")
        return logs[-limit:] if logs else []
    
    def log_action(self, log_data: Dict):
        """Alias for add_audit_log to match MongoDB interface"""
        action = log_data.get("action", "unknown")
        self.add_audit_log(action, log_data)
    
    # ========== UTILITY METHODS ==========
    
    def clear_all_data(self):
        """Clear all data (use with caution)"""
        try:
            for name in self.collections.keys():
                if name == "statistics":
                    self._save_collection(name, [{
                        "total_scans": 0,
                        "normal_findings": 0,
                        "abnormal_findings": 0,
                        "last_updated": datetime.now().isoformat()
                    }])
                else:
                    self._save_collection(name, [])
            logger.info("✅ All data cleared")
        except Exception as e:
            logger.error(f"Error clearing data: {e}")
    
    def export_data(self) -> Dict:
        """Export all data as a dictionary"""
        return {
            name: self._load_collection(name)
            for name in self.collections.keys()
        }


# Create singleton instance
local_db = None

def get_local_database() -> LocalDatabase:
    """Get or create the local database instance"""
    global local_db
    if local_db is None:
        local_db = LocalDatabase()
    return local_db


# Test the database
if __name__ == "__main__":
    db = get_local_database()
    print(f"Database connected: {db.is_connected()}")
    print(f"Database directory: {db.db_dir}")
    
    # Test adding analysis
    test_analysis = {
        "patient_id": "TEST001",
        "modality": "Chest X-Ray",
        "diagnosis": "Normal - No abnormalities detected",
        "confidence": 0.85,
        "severity": "Normal"
    }
    
    analysis_id = db.save_analysis(test_analysis)
    print(f"Saved analysis: {analysis_id}")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"Statistics: {stats}")
